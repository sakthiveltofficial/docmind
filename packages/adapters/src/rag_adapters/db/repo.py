"""Repository functions. All of them expect a tenant-scoped session (RLS applies),
except the outbox functions which run in a system session."""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any

from rag_core.domain.models import DocStatus, Principal
from sqlalchemy import func, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from rag_adapters.db.models import (
    AuditLog,
    Conversation,
    Document,
    Memory,
    Message,
    Outbox,
    Project,
    Tenant,
    Usage,
    User,
    UserSettings,
)

# ------------------------------------------------------------------ tenants / users


async def ensure_tenant(s: AsyncSession, tenant_id: str) -> None:
    await s.execute(insert(Tenant).values(id=tenant_id).on_conflict_do_nothing())


async def upsert_user(s: AsyncSession, p: Principal) -> None:
    values = dict(
        id=p.user_id,
        tenant_id=p.tenant_id,
        email=p.email,
        name=p.name,
        roles=sorted(r.value for r in p.roles),
        groups=list(p.groups),
        last_seen_at=datetime.now(UTC),
    )
    stmt = insert(User).values(**values)
    await s.execute(
        stmt.on_conflict_do_update(
            index_elements=[User.id],
            set_={
                k: stmt.excluded[k] for k in ("email", "name", "roles", "groups", "last_seen_at")
            },
        )
    )


async def get_index_version(s: AsyncSession, tenant_id: str) -> int:
    v = await s.scalar(select(Tenant.index_version).where(Tenant.id == tenant_id))
    return int(v or 1)


async def bump_index_version(s: AsyncSession, tenant_id: str) -> int:
    await ensure_tenant(s, tenant_id)
    v = await s.scalar(
        update(Tenant)
        .where(Tenant.id == tenant_id)
        .values(index_version=Tenant.index_version + 1)
        .returning(Tenant.index_version)
    )
    return int(v or 1)


async def list_users(s: AsyncSession) -> list[User]:
    return list((await s.scalars(select(User).order_by(User.email))).all())


async def known_groups(s: AsyncSession) -> list[str]:
    rows = await s.scalars(select(func.unnest(User.groups)).distinct())
    return sorted(set(rows.all()))


# ------------------------------------------------------------------ documents


async def create_document(s: AsyncSession, **fields: Any) -> Document:
    doc = Document(id=fields.pop("id", None) or str(uuid.uuid4()), **fields)
    s.add(doc)
    await s.flush()
    return doc


async def get_document(s: AsyncSession, doc_id: str, for_update: bool = False) -> Document | None:
    stmt = select(Document).where(Document.id == doc_id)
    if for_update:
        stmt = stmt.with_for_update()
    return await s.scalar(stmt)


async def list_documents(
    s: AsyncSession, principals: Iterable[str], read_all: bool, limit: int = 500
) -> list[Document]:
    stmt = select(Document).where(Document.status != DocStatus.DELETING.value)
    if not read_all:
        stmt = stmt.where(Document.acl.overlap(sorted(principals)))
    stmt = stmt.order_by(Document.created_at.desc()).limit(limit)
    return list((await s.scalars(stmt)).all())


async def list_owned_documents(
    s: AsyncSession,
    owner_id: str,
    *,
    conversation_id: str | None = None,
    project_id: str | None = None,
    limit: int = 500,
) -> list[tuple[Document, str | None, str | None]]:
    """The user's documents with where they are used: (doc, chat title, project name)."""
    stmt = (
        select(Document, Conversation.title, Project.name)
        .outerjoin(Conversation, Conversation.id == Document.conversation_id)
        .outerjoin(Project, Project.id == Document.project_id)
        .where(
            Document.owner_id == owner_id,
            # never-completed uploads (the browser gave up) are not documents yet
            Document.status.not_in([DocStatus.DELETING.value, DocStatus.PENDING_UPLOAD.value]),
        )
    )
    if conversation_id:
        stmt = stmt.where(Document.conversation_id == conversation_id)
    if project_id:
        stmt = stmt.where(Document.project_id == project_id)
    stmt = stmt.order_by(Document.created_at.desc()).limit(limit)
    return [(d, t, n) for d, t, n in (await s.execute(stmt)).all()]


async def scope_file_details(
    s: AsyncSession, token: str, limit: int = 200
) -> list[tuple[Document, str | None]]:
    """Every file a chat scope holds, any status, with the title of the chat it was attached
    in (None for project-level files). Agents use it to describe their workspace."""
    rows = await s.execute(
        select(Document, Conversation.title)
        .outerjoin(Conversation, Conversation.id == Document.conversation_id)
        .where(
            Document.acl.contains([token]),
            Document.status.not_in([DocStatus.DELETING.value, DocStatus.PENDING_UPLOAD.value]),
        )
        .order_by(Document.created_at)
        .limit(limit)
    )
    return [(d, t) for d, t in rows.all()]


async def list_scope_files(s: AsyncSession, token: str, limit: int = 200) -> dict[str, str]:
    """Ready files a chat scope can read: {doc_id: filename}. Agents see this list."""
    rows = await s.execute(
        select(Document.id, Document.filename)
        .where(
            Document.acl.contains([token]),
            Document.status.in_([DocStatus.READY.value, DocStatus.DUPLICATE.value]),
        )
        .order_by(Document.filename)
        .limit(limit)
    )
    return {doc_id: filename for doc_id, filename in rows.all()}


async def count_scope_documents(s: AsyncSession, token: str) -> dict[str, int]:
    """How many documents a chat scope holds, by state: {"ready": n, "processing": m}."""
    rows = await s.execute(
        select(Document.status, func.count())
        .where(
            Document.acl.contains([token]),
            Document.status.not_in([DocStatus.DELETING.value, DocStatus.PENDING_UPLOAD.value]),
        )
        .group_by(Document.status)
    )
    out = {"ready": 0, "processing": 0, "failed": 0}
    for status, n in rows.all():
        if status in (DocStatus.READY.value, DocStatus.DUPLICATE.value):
            out["ready"] += n
        elif status == DocStatus.FAILED.value:
            out["failed"] += n
        else:
            out["processing"] += n
    return out


async def readable_doc_ids(
    s: AsyncSession, doc_ids: Sequence[str], principals: Iterable[str]
) -> set[str]:
    """The post-retrieval re-check: which of these docs can the user read RIGHT NOW."""
    if not doc_ids:
        return set()
    rows = await s.scalars(
        select(Document.id).where(
            Document.id.in_(list(doc_ids)),
            Document.status == DocStatus.READY.value,
            Document.acl.overlap(sorted(principals)),
        )
    )
    return set(rows.all())


# A copy in one of these states doesn't count: it isn't (and won't be) indexed.
_NOT_A_COPY = (DocStatus.FAILED.value, DocStatus.DELETING.value, DocStatus.DUPLICATE.value)


def _place(conversation_id: str | None, project_id: str | None) -> str:
    """Where a file lives for dedup: its project (every chat in a project sees every project
    file), else its standalone chat."""
    return f"project:{project_id}" if project_id else f"chat:{conversation_id}"


async def find_duplicate(
    s: AsyncSession,
    *,
    sha256: str,
    owner_id: str,
    conversation_id: str | None,
    project_id: str | None,
    exclude_id: str | None = None,
) -> Document | None:
    """The oldest copy of the same bytes IN THE SAME PLACE (same project, or same standalone
    chat), indexed or still being processed. The same file in two standalone chats is not a
    duplicate: each chat may only read its own files."""
    where = (
        Document.project_id == project_id
        if project_id
        else (Document.conversation_id == conversation_id) & Document.project_id.is_(None)
    )
    q = select(Document).where(
        Document.sha256 == sha256,
        Document.owner_id == owner_id,
        where,
        Document.status.not_in(_NOT_A_COPY),
    )
    if exclude_id:
        q = q.where(Document.id != exclude_id)
    return await s.scalar(q.order_by(Document.created_at).limit(1))


async def lock_content(
    s: AsyncSession,
    *,
    sha256: str,
    owner_id: str,
    conversation_id: str | None,
    project_id: str | None,
) -> None:
    """Serialise duplicate checks for the same bytes in the same place until the transaction
    ends, so two copies processed at the same moment can't both decide they are the first."""
    key = f"{owner_id}|{_place(conversation_id, project_id)}|{sha256}"
    await s.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"), {"k": key})


async def claim_content(s: AsyncSession, doc_id: str, sha256: str) -> None:
    """Record a document's content hash; from now on a later copy finds this one."""
    await s.execute(update(Document).where(Document.id == doc_id).values(sha256=sha256))


async def set_status(s: AsyncSession, doc_id: str, status: DocStatus, **extra: Any) -> None:
    await s.execute(
        update(Document)
        .where(Document.id == doc_id)
        .values(status=status.value, updated_at=datetime.now(UTC), **extra)
    )


async def list_all_documents(s: AsyncSession) -> list[Document]:
    return list(
        (
            await s.scalars(
                select(Document).where(
                    Document.status.in_([DocStatus.READY.value, DocStatus.FAILED.value])
                )
            )
        ).all()
    )


async def delete_document_row(s: AsyncSession, doc_id: str) -> None:
    doc = await get_document(s, doc_id)
    if doc:
        await s.delete(doc)


# ------------------------------------------------------------------ outbox (no RLS)


async def add_outbox(
    s: AsyncSession, *, topic: str, key: str, payload: dict[str, Any], headers: dict[str, str]
) -> None:
    s.add(Outbox(topic=topic, key=key, payload=payload, headers=headers))


async def claim_outbox(s: AsyncSession, limit: int = 100) -> list[Outbox]:
    """FOR UPDATE SKIP LOCKED: many relay replicas can run safely in parallel."""
    stmt = (
        select(Outbox)
        .where(Outbox.published_at.is_(None))
        .order_by(Outbox.id)
        .limit(limit)
        .with_for_update(skip_locked=True)
    )
    return list((await s.scalars(stmt)).all())


async def outbox_lag(s: AsyncSession) -> int:
    return int(await s.scalar(select(func.count()).where(Outbox.published_at.is_(None))) or 0)


# ------------------------------------------------------------------ chat


async def create_conversation(
    s: AsyncSession, p: Principal, title: str, project_id: str | None = None
) -> Conversation:
    c = Conversation(
        id=str(uuid.uuid4()),
        tenant_id=p.tenant_id,
        user_id=p.user_id,
        title=title[:200],
        project_id=project_id,
    )
    s.add(c)
    await s.flush()
    return c


async def get_conversation(s: AsyncSession, conv_id: str, user_id: str) -> Conversation | None:
    return await s.scalar(
        select(Conversation).where(Conversation.id == conv_id, Conversation.user_id == user_id)
    )


async def list_conversations(
    s: AsyncSession,
    user_id: str,
    limit: int = 50,
    query: str | None = None,
    project_id: str | None = None,
    standalone_only: bool = False,
) -> list[Conversation]:
    stmt = select(Conversation).where(Conversation.user_id == user_id)
    if project_id:
        stmt = stmt.where(Conversation.project_id == project_id)
    elif standalone_only:
        stmt = stmt.where(Conversation.project_id.is_(None))
    if query:
        like = f"%{query.replace('%', '').replace('_', '')}%"
        stmt = stmt.where(Conversation.title.ilike(like))
    stmt = stmt.order_by(Conversation.pinned.desc(), Conversation.updated_at.desc()).limit(limit)
    return list((await s.scalars(stmt)).all())


async def update_conversation(
    s: AsyncSession, conv_id: str, user_id: str, **fields: Any
) -> Conversation | None:
    conv = await get_conversation(s, conv_id, user_id)
    if conv is None:
        return None
    for key, value in fields.items():
        setattr(conv, key, value)
    await s.flush()
    return conv


async def delete_conversation(s: AsyncSession, conv_id: str, user_id: str) -> list[Document]:
    """Deletes the chat and returns the documents that must go with it: files attached only
    to this chat. Files attached inside a project chat stay, as project files."""
    conv = await get_conversation(s, conv_id, user_id)
    if not conv:
        raise LookupError(conv_id)
    docs = list(
        (
            await s.scalars(
                select(Document).where(
                    Document.conversation_id == conv_id,
                    Document.project_id.is_(None),
                    Document.status != DocStatus.DELETING.value,
                )
            )
        ).all()
    )
    await s.execute(Message.__table__.delete().where(Message.conversation_id == conv_id))
    await s.delete(conv)
    return docs


# ------------------------------------------------------------------ projects


async def create_project(s: AsyncSession, p: Principal, name: str, description: str) -> Project:
    pr = Project(
        id=str(uuid.uuid4()),
        tenant_id=p.tenant_id,
        user_id=p.user_id,
        name=name[:120],
        description=description,
    )
    s.add(pr)
    await s.flush()
    return pr


async def get_project(s: AsyncSession, project_id: str, user_id: str) -> Project | None:
    return await s.scalar(
        select(Project).where(Project.id == project_id, Project.user_id == user_id)
    )


async def list_projects(s: AsyncSession, user_id: str) -> list[tuple[Project, int, int]]:
    """Projects with (number of chats, number of files), most recently used first."""
    chats = (
        select(func.count())
        .select_from(Conversation)
        .where(Conversation.project_id == Project.id)
        .scalar_subquery()
    )
    files = (
        select(func.count())
        .select_from(Document)
        .where(Document.project_id == Project.id, Document.status != DocStatus.DELETING.value)
        .scalar_subquery()
    )
    rows = await s.execute(
        select(Project, chats, files)
        .where(Project.user_id == user_id)
        .order_by(Project.updated_at.desc())
    )
    return [(p, int(c), int(f)) for p, c, f in rows.all()]


async def touch_project(s: AsyncSession, project_id: str) -> None:
    await s.execute(
        update(Project).where(Project.id == project_id).values(updated_at=datetime.now(UTC))
    )


async def delete_project(s: AsyncSession, project_id: str, user_id: str) -> list[Document]:
    """Deletes the project, its chats and messages; returns its documents for deletion."""
    pr = await get_project(s, project_id, user_id)
    if pr is None:
        raise LookupError(project_id)
    docs = list(
        (
            await s.scalars(
                select(Document).where(
                    Document.project_id == project_id,
                    Document.status != DocStatus.DELETING.value,
                )
            )
        ).all()
    )
    conv_ids = select(Conversation.id).where(Conversation.project_id == project_id)
    await s.execute(Message.__table__.delete().where(Message.conversation_id.in_(conv_ids)))
    await s.execute(Conversation.__table__.delete().where(Conversation.project_id == project_id))
    await s.delete(pr)
    return docs


async def list_messages(s: AsyncSession, conv_id: str, limit: int = 200) -> list[Message]:
    """The visible thread: messages hidden by a rewind are left out everywhere (UI, history,
    memory, compaction)."""
    return list(
        (
            await s.scalars(
                select(Message)
                .where(Message.conversation_id == conv_id, Message.rewound_at.is_(None))
                .order_by(Message.created_at, Message.id)
                .limit(limit)
            )
        ).all()
    )


async def add_message(s: AsyncSession, **fields: Any) -> Message:
    m = Message(id=fields.pop("id", None) or str(uuid.uuid4()), **fields)
    s.add(m)
    await s.execute(
        update(Conversation)
        .where(Conversation.id == m.conversation_id)
        .values(updated_at=datetime.now(UTC))
    )
    await s.flush()
    return m


async def set_feedback(
    s: AsyncSession, message_id: str, user_id: str, score: int, comment: str | None
) -> Message | None:
    msg = await s.scalar(
        select(Message).where(Message.id == message_id, Message.user_id == user_id)
    )
    if msg:
        msg.feedback = score
        msg.feedback_comment = comment
    return msg


# ------------------------------------------------------------------ audit / usage


async def add_audit(s: AsyncSession, **fields: Any) -> None:
    s.add(AuditLog(**fields))


async def list_audit(s: AsyncSession, limit: int = 100) -> list[AuditLog]:
    return list((await s.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(limit))).all())


async def add_usage(
    s: AsyncSession,
    tenant_id: str,
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_hit: bool = False,
) -> None:
    stmt = insert(Usage).values(
        tenant_id=tenant_id,
        day=date.today(),
        requests=1,
        cache_hits=1 if cache_hit else 0,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
    await s.execute(
        stmt.on_conflict_do_update(
            index_elements=[Usage.tenant_id, Usage.day],
            set_={
                "requests": Usage.requests + 1,
                "cache_hits": Usage.cache_hits + stmt.excluded.cache_hits,
                "input_tokens": Usage.input_tokens + stmt.excluded.input_tokens,
                "output_tokens": Usage.output_tokens + stmt.excluded.output_tokens,
            },
        )
    )


async def usage_since(s: AsyncSession, days: int = 30) -> list[Usage]:
    since = date.today() - timedelta(days=days)
    return list(
        (await s.scalars(select(Usage).where(Usage.day >= since).order_by(Usage.day))).all()
    )


# ----------------------------------------------------------------------------- memory


async def get_user_settings(s: AsyncSession, tenant_id: str, user_id: str) -> UserSettings:
    row = await s.get(UserSettings, (tenant_id, user_id))
    return row or UserSettings(
        tenant_id=tenant_id, user_id=user_id, instructions="", memory_enabled=True
    )


async def save_user_settings(
    s: AsyncSession, tenant_id: str, user_id: str, **fields: Any
) -> UserSettings:
    stmt = insert(UserSettings).values(tenant_id=tenant_id, user_id=user_id, **fields)
    stmt = stmt.on_conflict_do_update(
        index_elements=[UserSettings.tenant_id, UserSettings.user_id],
        set_={**fields, "updated_at": func.now()},
    )
    await s.execute(stmt)
    await s.flush()
    s.expire_all()
    return await get_user_settings(s, tenant_id, user_id)


async def list_memories(s: AsyncSession, user_id: str, limit: int = 100) -> list[Memory]:
    """Newest first."""
    return list(
        (
            await s.scalars(
                select(Memory)
                .where(Memory.user_id == user_id)
                .order_by(Memory.created_at.desc())
                .limit(limit)
            )
        ).all()
    )


async def add_memory(
    s: AsyncSession,
    *,
    tenant_id: str,
    user_id: str,
    content: str,
    source: str = "manual",
    conversation_id: str | None = None,
    max_items: int = 50,
) -> Memory:
    m = Memory(
        id=str(uuid.uuid4()),
        tenant_id=tenant_id,
        user_id=user_id,
        content=content,
        source=source,
        conversation_id=conversation_id,
    )
    s.add(m)
    await s.flush()
    # Bounded memory: evict the oldest AUTO memories first, never manual ones.
    total = (
        await s.scalar(select(func.count()).select_from(Memory).where(Memory.user_id == user_id))
        or 0
    )
    if total > max_items:
        victims = (
            await s.scalars(
                select(Memory.id)
                .where(Memory.user_id == user_id, Memory.source == "auto")
                .order_by(Memory.created_at)
                .limit(total - max_items)
            )
        ).all()
        if victims:
            await s.execute(Memory.__table__.delete().where(Memory.id.in_(victims)))
    return m


async def delete_memory(s: AsyncSession, memory_id: str, user_id: str) -> bool:
    res = await s.execute(
        Memory.__table__.delete().where(Memory.id == memory_id, Memory.user_id == user_id)
    )
    return bool(res.rowcount)


async def clear_memories(s: AsyncSession, user_id: str) -> int:
    res = await s.execute(Memory.__table__.delete().where(Memory.user_id == user_id))
    return int(res.rowcount or 0)


# ----------------------------------------------------------------------------- checkpoints


class RewindError(Exception):
    pass


async def rewind_to(
    s: AsyncSession, conv: Conversation, message_id: str
) -> tuple[str, list[Message]]:
    """Hide a user message and everything after it. Returns (rewind_id, hidden messages)."""
    visible = await list_messages(s, conv.id, limit=5000)
    idx = next((i for i, m in enumerate(visible) if m.id == message_id), None)
    if idx is None or visible[idx].role != "user":
        raise LookupError("checkpoint not found")
    if idx < (conv.compacted_count or 0):
        raise RewindError(
            "That turn is already folded into the conversation summary; rewind to a later one."
        )
    rewind_id = str(uuid.uuid4())
    now = datetime.now(UTC)
    hidden = visible[idx:]
    for m in hidden:
        m.rewound_at = now
        m.rewind_id = rewind_id
    conv.updated_at = now
    return rewind_id, hidden


async def latest_rewind(s: AsyncSession, conv_id: str) -> tuple[str, int] | None:
    """The most recent rewind, if it can still be restored (nothing was sent since)."""
    row = (
        await s.execute(
            select(Message.rewind_id, func.max(Message.rewound_at), func.count())
            .where(
                Message.conversation_id == conv_id,
                Message.rewind_id.is_not(None),
                Message.rewound_at.is_not(None),
            )
            .group_by(Message.rewind_id)
            .order_by(func.max(Message.rewound_at).desc())
            .limit(1)
        )
    ).first()
    if row is None:
        return None
    rewind_id, at, count = row
    newer = await s.scalar(
        select(func.count()).where(
            Message.conversation_id == conv_id,
            Message.rewound_at.is_(None),
            Message.created_at > at,
        )
    )
    return None if newer else (rewind_id, int(count))


async def restore_rewind(s: AsyncSession, conv_id: str, rewind_id: str) -> int:
    latest = await latest_rewind(s, conv_id)
    if latest is None or latest[0] != rewind_id:
        raise RewindError("This chat has continued since the rewind, so it can't be restored.")
    msgs = (
        await s.scalars(
            select(Message).where(
                Message.conversation_id == conv_id, Message.rewind_id == rewind_id
            )
        )
    ).all()
    for m in msgs:
        m.rewound_at = None
        m.rewind_id = None
    return len(msgs)
