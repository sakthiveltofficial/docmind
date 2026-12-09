"""Signed access scopes for agent tools.

query-api authenticates the user and decides what a turn may read: the tenant, the ACL
principals and the files in the chat. It signs that as a short-lived token (HMAC-SHA256).
Agents pass the token through to their MCP tools without reading it; the docs MCP server
verifies it and searches only inside it.

So the component that handles untrusted text (an agent running an LLM over documents and
web pages) never holds the key and cannot widen what it can see: a prompt-injected agent can
ask for anything, but only gets passages inside the user's scope.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass

from rag_core.domain.models import AccessScope


class ScopeError(PermissionError):
    pass


@dataclass(frozen=True)
class SignedScope:
    scope: AccessScope
    files: dict[str, str]  # doc_id -> filename, the files this chat may read
    expires_at: float


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _mac(secret: str, body: str) -> str:
    return _b64(hmac.new(secret.encode(), body.encode(), hashlib.sha256).digest())


def sign_scope(scope: AccessScope, files: dict[str, str], secret: str, ttl_seconds: int) -> str:
    payload = {
        "tenant": scope.tenant_id,
        "principals": sorted(scope.principals),
        "files": files,
        "exp": time.time() + ttl_seconds,
    }
    body = _b64(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode())
    return f"{body}.{_mac(secret, body)}"


def verify_scope(token: str, secret: str) -> SignedScope:
    try:
        body, mac = token.split(".", 1)
    except ValueError as exc:
        raise ScopeError("malformed scope token") from exc
    if not hmac.compare_digest(mac, _mac(secret, body)):
        raise ScopeError("scope token signature does not match")
    payload = json.loads(_unb64(body))
    if payload["exp"] < time.time():
        raise ScopeError("scope token expired")
    return SignedScope(
        scope=AccessScope(tenant_id=payload["tenant"], principals=frozenset(payload["principals"])),
        files={str(k): str(v) for k, v in payload["files"].items()},
        expires_at=float(payload["exp"]),
    )
