"""HTTP-agnostic helpers shared by both APIs: authenticate a bearer header and
just-in-time provision the tenant/user rows."""

from __future__ import annotations

from rag_core.domain.models import Principal

from rag_adapters.auth import AuthError, TokenVerifier
from rag_adapters.cache import RedisStore
from rag_adapters.db import Database, repo


async def authenticate(authorization: str | None, verifier: TokenVerifier) -> Principal:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise AuthError("missing bearer token")
    return await verifier.verify(authorization.split(" ", 1)[1].strip())


async def provision(principal: Principal, db: Database, redis: RedisStore) -> None:
    """JIT provisioning from token claims, throttled to once per 10 min per user.
    (Production: SCIM sync from the IdP instead.)"""
    if not await redis.once(f"seen:{principal.tenant_id}:{principal.user_id}", 600):
        return
    async with db.tenant_session(principal.tenant_id) as s:
        await repo.ensure_tenant(s, principal.tenant_id)
        await repo.upsert_user(s, principal)
