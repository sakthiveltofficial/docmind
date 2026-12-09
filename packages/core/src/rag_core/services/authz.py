"""Authorization: which documents a chat may read.

Today the model is deliberately simple: every document belongs to ONE user, and only that
user can see or use it. A document is attached to a chat, to a project, or to both (a file
dropped into a chat that lives in a project), and that placement is written onto the
document and every one of its chunks as ACL tokens:

    owner:<user>      always: the owner's own listing and live status
    chat:<chat>       attached in a chat
    project:<project> attached to a project (directly, or from one of its chats)

A conversation retrieves with exactly ONE token (see `chat_scope`): its project's token if
it lives in a project, so every project file is shared by every chat in the project; or
its own chat token, so a file attached in one chat never surfaces in another.

Tenants are still enforced underneath (Postgres RLS + a tenant filter on every vector
search): each signed-up user gets a private tenant. That is the seam for growing into
team workspaces with role-based access later (see README, "Scaling up").
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

from rag_core.domain.models import AccessScope


def owner_token(user_id: str) -> str:
    return f"owner:{user_id}"


def chat_token(conversation_id: str) -> str:
    return f"chat:{conversation_id}"


def project_token(project_id: str) -> str:
    return f"project:{project_id}"


def attachment_acl(
    *, owner_id: str, conversation_id: str | None = None, project_id: str | None = None
) -> list[str]:
    """The ACL denormalised onto every chunk of a document. Sorted for stable diffs/tests."""
    if not conversation_id and not project_id:
        raise ValueError("a document must belong to a chat or a project")
    acl = {owner_token(owner_id)}
    if conversation_id:
        acl.add(chat_token(conversation_id))
    if project_id:
        acl.add(project_token(project_id))
    return sorted(acl)


def chat_scope(tenant_id: str, conversation_id: str, project_id: str | None) -> AccessScope:
    """What one conversation may retrieve. The caller must have verified the user owns it."""
    token = project_token(project_id) if project_id else chat_token(conversation_id)
    return AccessScope(tenant_id=tenant_id, principals=frozenset({token}))


def can_read(principals: frozenset[str], acl: Iterable[str]) -> bool:
    return not principals.isdisjoint(acl)


def acl_fingerprint(principals: frozenset[str]) -> str:
    """Cache entries are partitioned by scope: two chats never share a cached answer."""
    joined = "\n".join(sorted(principals))
    return hashlib.sha256(joined.encode()).hexdigest()[:24]
