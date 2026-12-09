from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException, Request
from rag_adapters.auth import AuthError, TokenVerifier
from rag_adapters.cache import RedisStore
from rag_adapters.db import Database
from rag_adapters.principals import authenticate, provision
from rag_core.config import Settings
from rag_core.domain.models import Principal
from rag_observability import bind_context


@dataclass
class AppState:
    settings: Settings
    db: Database
    redis: RedisStore
    blob: Any
    verifier: TokenVerifier


def get_state(request: Request) -> AppState:
    return request.app.state.ctx


async def get_principal(request: Request) -> Principal:
    st = get_state(request)
    try:
        principal = await authenticate(request.headers.get("authorization"), st.verifier)
    except AuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    bind_context(tenant_id=principal.tenant_id, user_id=principal.user_id)
    await provision(principal, st.db, st.redis)
    return principal
