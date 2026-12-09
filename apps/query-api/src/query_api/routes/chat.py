from __future__ import annotations

import dataclasses
import json
import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from rag_adapters.db import repo
from rag_core.domain import DocStatus, DocumentEvent, Topics
from rag_core.domain.models import Principal
from rag_core.services.authz import acl_fingerprint, chat_scope
from rag_observability import current_trace_id, get_logger, inject_headers
from sse_starlette.sse import EventSourceResponse

from query_api.graph.state import ChatState
from query_api.memory import (
    as_turns,
    load_profile,
    prepare_short_term,
    schedule_memory_extraction,
    usage_for,
)
from query_api.state import AppState, get_principal, get_state
from query_api.turn import finalize_turn

router = APIRouter(tags=["chat"])
log = get_logger(__name__)


class ChatIn(BaseModel):
    # May be empty when files are attached: "attach and press Enter" gets an overview.
    message: str = Field(default="", max_length=4000)
    conversation_id: str | None = None
    # Starting a new chat inside a project.
    project_id: str | None = Field(default=None, max_length=36)
    model: str | None = Field(default=None, max_length=100)
    # Files attached in the composer for this message (already uploaded to this chat).
    attachment_ids: list[str] = Field(default_factory=list, max_length=20)


class NewConversationIn(BaseModel):
    title: str = Field(default="New chat", min_length=1, max_length=200)
    project_id: str | None = Field(default=None, max_length=36)


STILL_PROCESSING = (
    "Your document is still being processed. I'll be able to answer as soon as it shows "
    "**Ready** in the attachment."
)


async def enqueue_deletes(s: Any, docs: list[Any]) -> None:
    """Delete documents through the pipeline (vectors, blobs, then the row)."""
    for doc in docs:
        await repo.set_status(s, doc.id, DocStatus.DELETING)
        event = DocumentEvent(
            type=Topics.DOC_DELETED, tenant_id=doc.tenant_id, doc_id=doc.id, version=doc.version
        )
        await repo.add_outbox(
            s,
            topic=Topics.DOC_DELETED,
            key=doc.id,
            payload=event.model_dump(mode="json"),
            headers=inject_headers(),
        )


class FeedbackIn(BaseModel):
    score: int = Field(ge=-1, le=1)
    comment: str | None = Field(default=None, max_length=2000)


async def _rate_limit(st: AppState, p: Principal) -> None:
    s = st.settings
    if not await st.redis.allow(f"rl:t:{p.tenant_id}", s.rate_limit_tenant_per_minute):
        raise HTTPException(429, "tenant rate limit exceeded, retry in a minute")
    if not await st.redis.allow(f"rl:u:{p.tenant_id}:{p.user_id}", s.rate_limit_user_per_minute):
        raise HTTPException(429, "rate limit exceeded, retry in a minute")


@router.get("/models")
async def models(
    _: Principal = Depends(get_principal), st: AppState = Depends(get_state)
) -> dict[str, Any]:
    return {"default": st.deps.llm.model_id, "models": list(st.llms)}


def render_workspace(conv_id: str, title: str, project: Any, files: list[Any]) -> str:
    """Facts the agents always know: what kind of chat this is and which files it can use."""
    lines = []
    if project is not None:
        lines.append(f'This chat ("{title}") is inside the project "{project.name}".')
        if (project.description or "").strip():
            lines.append(f"Project description: {project.description.strip()[:500]}")
        lines.append(
            "It can use the project's files (shared by every chat in the project) and files "
            "attached in its chats."
        )
    else:
        lines.append(
            f'This is a standalone chat ("{title}"), not part of any project. It can use only '
            "the files attached to this chat; project files are not available here."
        )
    if not files:
        lines.append("Files: none yet.")
    else:
        lines.append(f"Files ({len(files)}):")
        for doc, chat_title in files:
            if doc.conversation_id == conv_id:
                origin = "attached in this chat"
            elif doc.conversation_id:
                origin = f'attached in the project chat "{chat_title or "untitled"}"'
            else:
                origin = "project file" if project is not None else "attached in this chat"
            facts = [origin]
            if doc.num_pages:
                facts.append(f"{doc.num_pages} page{'s' if doc.num_pages != 1 else ''}")
            if doc.status not in ("ready", "duplicate"):
                facts.append(f"status: {doc.status}")
            lines.append(f"- {doc.filename} ({', '.join(facts)})")
    return "\n".join(lines)


@router.post("/chat")
async def chat(
    body: ChatIn, p: Principal = Depends(get_principal), st: AppState = Depends(get_state)
) -> EventSourceResponse:
    if not body.message.strip() and not body.attachment_ids:
        raise HTTPException(422, "type a message or attach a file")
    model = body.model or st.deps.llm.model_id
    if model not in st.llms:
        raise HTTPException(422, f"unknown model {model!r}; allowed: {', '.join(st.llms)}")
    await _rate_limit(st, p)

    async with st.db.tenant_session(p.tenant_id) as s:
        await repo.ensure_tenant(s, p.tenant_id)
        conv = None
        if body.conversation_id:
            conv = await repo.get_conversation(s, body.conversation_id, p.user_id)
            if conv is None:
                raise HTTPException(404, "conversation not found")
        if conv is None:
            if body.project_id and await repo.get_project(s, body.project_id, p.user_id) is None:
                raise HTTPException(404, "project not found")
            conv = await repo.create_conversation(
                s, p, body.message.strip()[:60] or "New chat", project_id=body.project_id
            )
        elif conv.title == "New chat":
            conv.title = body.message.strip()[:60] or conv.title  # created empty to attach files
        if conv.project_id:
            await repo.touch_project(s, conv.project_id)
        scope = chat_scope(p.tenant_id, conv.id, conv.project_id)
        (token,) = scope.principals
        docs = await repo.count_scope_documents(s, token)
        scope_files = await repo.list_scope_files(s, token)
        project = await repo.get_project(s, conv.project_id, p.user_id) if conv.project_id else None
        workspace = render_workspace(
            conv.id, conv.title, project, await repo.scope_file_details(s, token)
        )
        attachments = []
        if body.attachment_ids:
            rows = await repo.list_owned_documents(s, p.user_id, conversation_id=conv.id)
            wanted = set(body.attachment_ids)
            attachments = [
                {"id": d.id, "filename": d.filename, "size_bytes": d.size_bytes}
                for d, _, _ in rows
                if d.id in wanted
            ]
        previous = await repo.list_messages(s, conv.id, limit=2000)
        profile = await load_profile(s, st.settings, p, st.memory)
        index_version = await repo.get_index_version(s, p.tenant_id)
        user_message = await repo.add_message(
            s,
            conversation_id=conv.id,
            tenant_id=p.tenant_id,
            user_id=p.user_id,
            role="user",
            content=body.message,
            attachments=attachments,
        )
    conversation_id = conv.id

    deps = dataclasses.replace(st.deps, llm=st.llms[model])
    question = body.message.strip()
    if not question:  # files only: ask the agents for an overview of what was attached
        names = ", ".join(a["filename"] for a in attachments) or "files"
        question = (
            f"I've attached {names}. Tell me briefly what each one is about, "
            "then ask what I'd like to know."
        )
        if conv.title == "New chat" and attachments:
            async with st.db.tenant_session(p.tenant_id) as s:
                c2 = await repo.get_conversation(s, conv.id, p.user_id)
                if c2 is not None:
                    c2.title = attachments[0]["filename"][:60]
    initial: ChatState = {
        "question": question,
        "history": [],
        "summary": "",
        "profile": profile.rendered,
        "profile_fp": profile.fingerprint,
        "memory_enabled": profile.memory_enabled,
        "tenant_id": p.tenant_id,
        "scope": scope,
        "acl_fp": acl_fingerprint(scope.principals),
        "index_version": index_version,
        "scope_files": scope_files,
        "workspace": workspace,
        "timings": {},
    }
    trace = st.llm_tracer.trace(
        name="chat",
        user_id=p.user_id,
        session_id=conversation_id,
        input=body.message,
        metadata={"tenant_id": p.tenant_id, "model": model, "otel_trace_id": current_trace_id()},
        tags=[f"tenant:{p.tenant_id}", f"model:{model}"],
    )
    message_id = str(uuid.uuid4())

    async def stream():  # type: ignore[no-untyped-def]
        started = time.perf_counter()
        yield {
            "event": "meta",
            "data": json.dumps(
                {
                    "conversation_id": conversation_id,
                    "message_id": message_id,
                    # the saved user message: the UI swaps its temporary id for this one, so
                    # actions on it (rewind) work without reloading the page
                    "user_message_id": user_message.id,
                    "model": model,
                }
            ),
        }
        final: ChatState = {}
        try:
            if docs["ready"] == 0 and docs["processing"]:
                # The only files here are still being processed: wait for them. (A chat with
                # no files at all still works: the supervisor answers general requests.)
                text = STILL_PROCESSING
                done = await finalize_turn(
                    db=st.db,
                    deps=deps,
                    principal=p,
                    conversation_id=conversation_id,
                    message_id=message_id,
                    final={**initial, "answer": text, "refusal": "processing"},
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    trace_id=None,
                )
                done["context"] = await _context(st, p, conversation_id)
                yield {"event": "token", "data": json.dumps({"type": "token", "text": text})}
                yield {"event": "done", "data": json.dumps(done, default=str)}
                return
            # Short-term memory: compact older turns first if the context is getting full.
            memory = await prepare_short_term(
                db=st.db,
                deps=deps,
                principal=p,
                conv=conv,
                messages=previous,
                profile=profile,
                question=question,
            )
            if memory.compacted:
                yield {
                    "event": "compacted",
                    "data": json.dumps(
                        {"compacted_count": memory.compacted_count, "summary": memory.summary}
                    ),
                }
            initial["history"] = memory.history
            initial["summary"] = memory.summary_with_recall()
            recall_step = None
            if memory.recalled:
                recall_step = {
                    "agent": "memory",
                    "action": "recall",
                    "input": "",
                    "found": len(memory.recalled),
                }
                yield {"event": "step", "data": json.dumps({"type": "step", **recall_step})}
            async for mode, chunk in st.graph.astream(
                initial,
                # thread_id: LangGraph checkpoints this turn's state under its message id
                config={"configurable": {"deps": deps, "trace": trace, "thread_id": message_id}},
                stream_mode=["custom", "values"],
            ):
                if mode == "custom":
                    yield {"event": chunk["type"], "data": json.dumps(chunk, default=str)}
                else:
                    final = chunk
            if recall_step:
                final = {**final, "agent_steps": [recall_step, *(final.get("agent_steps") or [])]}
            latency_ms = int((time.perf_counter() - started) * 1000)
            done = await finalize_turn(
                db=st.db,
                deps=deps,
                principal=p,
                conversation_id=conversation_id,
                message_id=message_id,
                final=final,
                latency_ms=latency_ms,
                trace_id=trace.id,
            )
            trace.update(
                output=done["answer"][:2000],
                metadata={
                    k: done[k]
                    for k in ("cached", "refusal", "grounded", "latency_ms", "timings", "agent")
                },
            )
            log.info(
                "chat_turn",
                latency_ms=latency_ms,
                cached=done["cached"],
                refusal=done["refusal"],
                grounded=done["grounded"],
                sources=len(done["citations"]),
            )
            after = usage_for(
                st.settings,
                profile,
                memory.summary,
                [
                    *memory.history,
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": done["answer"]},
                ],
            )
            done["context"] = after.to_dict()
            yield {"event": "done", "data": json.dumps(done, default=str)}
            # Learn only from words the user typed: an attach-only send has a generated
            # question naming the files, and file names must not become memories.
            if final.get("refusal") != "blocked" and body.message.strip():
                schedule_memory_extraction(
                    st.memory, deps, p, profile, body.message.strip(), conversation_id
                )
        except Exception as exc:
            log.exception("chat_failed")
            trace.update(output=None, metadata={"error": str(exc)[:500]})
            yield {
                "event": "error",
                "data": json.dumps(
                    {"message": "Something went wrong answering this question. Please try again."}
                ),
            }

    return EventSourceResponse(stream(), ping=15)


@router.get("/conversations")
async def conversations(
    q: str | None = None,
    limit: int = 50,
    project_id: str | None = None,
    standalone: bool = False,
    p: Principal = Depends(get_principal),
    st: AppState = Depends(get_state),
) -> dict[str, Any]:
    """The user's chats. `standalone=true` hides chats that live inside a project."""
    async with st.db.tenant_session(p.tenant_id) as s:
        convs = await repo.list_conversations(
            s,
            p.user_id,
            limit=min(limit, 200),
            query=(q or "").strip()[:100] or None,
            project_id=project_id,
            standalone_only=standalone,
        )
    return {
        "conversations": [
            {
                "id": c.id,
                "title": c.title,
                "project_id": c.project_id,
                "pinned": c.pinned,
                "updated_at": c.updated_at.isoformat(),
            }
            for c in convs
        ]
    }


@router.post("/conversations", status_code=201)
async def new_conversation(
    body: NewConversationIn,
    p: Principal = Depends(get_principal),
    st: AppState = Depends(get_state),
) -> dict[str, Any]:
    """An empty chat, so files can be attached before the first question."""
    async with st.db.tenant_session(p.tenant_id) as s:
        await repo.ensure_tenant(s, p.tenant_id)
        if body.project_id and await repo.get_project(s, body.project_id, p.user_id) is None:
            raise HTTPException(404, "project not found")
        conv = await repo.create_conversation(s, p, body.title, project_id=body.project_id)
        return conv.to_dict()


class ConversationPatch(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    pinned: bool | None = None


@router.patch("/conversations/{conversation_id}")
async def patch_conversation(
    conversation_id: str,
    body: ConversationPatch,
    p: Principal = Depends(get_principal),
    st: AppState = Depends(get_state),
) -> dict[str, Any]:
    fields = body.model_dump(exclude_none=True)
    async with st.db.tenant_session(p.tenant_id) as s:
        conv = await repo.update_conversation(s, conversation_id, p.user_id, **fields)
        if conv is None:
            raise HTTPException(404, "conversation not found")
        return conv.to_dict()


async def _context(st: AppState, p: Principal, conversation_id: str | None) -> dict[str, Any]:
    async with st.db.tenant_session(p.tenant_id) as s:
        profile = await load_profile(s, st.settings, p, st.memory)
        summary, history, conv = "", [], None
        if conversation_id:
            conv = await repo.get_conversation(s, conversation_id, p.user_id)
            if conv is None:
                raise HTTPException(404, "conversation not found")
            msgs = await repo.list_messages(s, conv.id, limit=2000)
            summary, history = conv.summary, as_turns(msgs[conv.compacted_count :])
        docs = {"ready": 0, "processing": 0, "failed": 0}
        if conv is not None:
            (token,) = chat_scope(p.tenant_id, conv.id, conv.project_id).principals
            docs = await repo.count_scope_documents(s, token)
    usage = usage_for(st.settings, profile, summary, history)
    return {
        **usage.to_dict(),
        "documents": docs,
        "compacted_count": conv.compacted_count if conv else 0,
        "compactions": conv.compactions if conv else 0,
        "memories_in_context": len(profile.memories),
    }


@router.get("/context")
async def context_usage(
    conversation_id: str | None = None,
    p: Principal = Depends(get_principal),
    st: AppState = Depends(get_state),
) -> dict[str, Any]:
    """Token breakdown of what the next turn will send (the right-panel context meter)."""
    return await _context(st, p, conversation_id)


@router.post("/conversations/{conversation_id}/compact")
async def compact_conversation(
    conversation_id: str, p: Principal = Depends(get_principal), st: AppState = Depends(get_state)
) -> dict[str, Any]:
    """Manual compaction ("/compact"): fold all but the last few turns into the summary."""
    async with st.db.tenant_session(p.tenant_id) as s:
        conv = await repo.get_conversation(s, conversation_id, p.user_id)
        if conv is None:
            raise HTTPException(404, "conversation not found")
        msgs = await repo.list_messages(s, conv.id, limit=2000)
        profile = await load_profile(s, st.settings, p, st.memory)
    memory = await prepare_short_term(
        db=st.db,
        deps=st.deps,
        principal=p,
        conv=conv,
        messages=msgs,
        profile=profile,
        question="",
        force=True,
    )
    return {
        "compacted": memory.compacted,
        "summary": memory.summary,
        "context": await _context(st, p, conversation_id),
    }


@router.get("/conversations/{conversation_id}/messages")
async def conversation_messages(
    conversation_id: str, p: Principal = Depends(get_principal), st: AppState = Depends(get_state)
) -> dict[str, Any]:
    async with st.db.tenant_session(p.tenant_id) as s:
        conv = await repo.get_conversation(s, conversation_id, p.user_id)
        if conv is None:
            raise HTTPException(404, "conversation not found")
        msgs = await repo.list_messages(s, conversation_id)
        restorable = await repo.latest_rewind(s, conversation_id)
    return {
        "conversation": conv.to_dict(),
        "messages": [m.to_dict() for m in msgs],
        "restorable": (
            {"rewind_id": restorable[0], "count": restorable[1]} if restorable else None
        ),
    }


@router.get("/conversations/{conversation_id}/messages/{message_id}/checkpoints")
async def turn_checkpoints(
    conversation_id: str,
    message_id: str,
    p: Principal = Depends(get_principal),
    st: AppState = Depends(get_state),
) -> dict[str, Any]:
    """The LangGraph checkpoints of one turn, oldest first: which node ran and what the
    state held after it. For debugging and audits ("why did the agent answer this?")."""
    async with st.db.tenant_session(p.tenant_id) as s:
        conv = await repo.get_conversation(s, conversation_id, p.user_id)
        ids = {m.id for m in await repo.list_messages(s, conversation_id)} if conv else set()
    if message_id not in ids:
        raise HTTPException(404, "message not found")
    if st.graph.checkpointer is None:
        return {"checkpoints": [], "enabled": False}
    steps = [
        snap
        async for snap in st.graph.aget_state_history({"configurable": {"thread_id": message_id}})
    ]
    return {"enabled": True, "checkpoints": [_checkpoint(snap) for snap in reversed(steps)]}


def _checkpoint(snap: Any) -> dict[str, Any]:
    v = snap.values or {}
    return {
        "checkpoint_id": snap.config["configurable"].get("checkpoint_id"),
        "step": (snap.metadata or {}).get("step"),
        "next": list(snap.next),
        "created_at": snap.created_at,
        "state": {
            "flags": v.get("flags"),
            "cached": bool(v.get("cached")),
            "agent_steps": len(v.get("agent_steps") or []),
            "evidence": [getattr(c, "filename", None) for c in v.get("chunks") or []],
            "acl_dropped": v.get("acl_dropped"),
            "refusal": v.get("refusal"),
            "answer": (v.get("answer") or "")[:300],
        },
    }


class RewindIn(BaseModel):
    message_id: str = Field(max_length=36)


class RestoreIn(BaseModel):
    rewind_id: str = Field(max_length=36)


@router.post("/conversations/{conversation_id}/rewind")
async def rewind(
    conversation_id: str,
    body: RewindIn,
    p: Principal = Depends(get_principal),
    st: AppState = Depends(get_state),
) -> dict[str, Any]:
    """Go back to a checkpoint: hide this user message and everything after it. The message
    text comes back so the composer can offer it for editing."""
    async with st.db.tenant_session(p.tenant_id) as s:
        conv = await repo.get_conversation(s, conversation_id, p.user_id)
        if conv is None:
            raise HTTPException(404, "conversation not found")
        try:
            rewind_id, hidden = await repo.rewind_to(s, conv, body.message_id)
        except LookupError:
            raise HTTPException(404, "checkpoint not found") from None
        except repo.RewindError as exc:
            raise HTTPException(409, str(exc)) from None
    return {
        "rewind_id": rewind_id,
        "count": len(hidden),
        "message": hidden[0].content,
        "context": await _context(st, p, conversation_id),
    }


@router.post("/conversations/{conversation_id}/restore")
async def restore(
    conversation_id: str,
    body: RestoreIn,
    p: Principal = Depends(get_principal),
    st: AppState = Depends(get_state),
) -> dict[str, Any]:
    """Undo the latest rewind, as long as the chat has not continued since."""
    async with st.db.tenant_session(p.tenant_id) as s:
        conv = await repo.get_conversation(s, conversation_id, p.user_id)
        if conv is None:
            raise HTTPException(404, "conversation not found")
        try:
            count = await repo.restore_rewind(s, conversation_id, body.rewind_id)
        except repo.RewindError as exc:
            raise HTTPException(409, str(exc)) from None
    return {"restored": count, "context": await _context(st, p, conversation_id)}


@router.delete("/conversations/{conversation_id}", status_code=204)
async def delete_conversation(
    conversation_id: str, p: Principal = Depends(get_principal), st: AppState = Depends(get_state)
) -> None:
    async with st.db.tenant_session(p.tenant_id) as s:
        try:
            docs = await repo.delete_conversation(s, conversation_id, p.user_id)
        except LookupError:
            raise HTTPException(404, "conversation not found") from None
        await enqueue_deletes(s, docs)
    if st.deps.recall is not None:
        try:
            await st.deps.recall.delete_conversation(
                tenant_id=p.tenant_id, conversation_id=conversation_id
            )
        except Exception:
            log.exception("recall_delete_failed")


@router.post("/messages/{message_id}/feedback")
async def feedback(
    message_id: str,
    body: FeedbackIn,
    p: Principal = Depends(get_principal),
    st: AppState = Depends(get_state),
) -> dict[str, str]:
    async with st.db.tenant_session(p.tenant_id) as s:
        msg = await repo.set_feedback(s, message_id, p.user_id, body.score, body.comment)
        if msg is None:
            raise HTTPException(404, "message not found")
        trace_id = msg.trace_id
    if trace_id:
        # 👎 answers feed the golden dataset (see eval/README): the quality flywheel.
        st.llm_tracer.score(
            trace_id=trace_id, name="user_feedback", value=body.score, comment=body.comment
        )
    return {"status": "ok"}
