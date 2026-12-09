"""OIDC access-token verification -> Principal.

Tenant, roles and groups come ONLY from the verified token. Local IdP is Keycloak:
  * roles  -> realm_access.roles (owner/admin/editor/viewer)
  * groups -> "groups" claim with full paths, e.g. ["/acme/finance"]
  * tenant -> explicit "tenant_id" claim if present, otherwise the top-level group
              ("/acme/finance" -> "acme"). In production a dedicated claim (or Keycloak
              Organizations / Okta org) is preferable; documented in ADR-006.
"""

from __future__ import annotations

import asyncio
from typing import Any

import jwt
from jwt import PyJWKClient
from rag_core.domain.models import Principal, Role


class AuthError(Exception):
    pass


def principal_from_claims(claims: dict[str, Any]) -> Principal:
    sub = claims.get("sub")
    if not sub:
        raise AuthError("token has no subject")

    raw_groups = [g if g.startswith("/") else f"/{g}" for g in claims.get("groups", []) or []]
    tenant = claims.get("tenant_id")
    if not tenant and raw_groups:
        tenant = raw_groups[0].split("/")[1]
    if not tenant:
        raise AuthError("user is not assigned to a tenant")

    # Ignore any group outside the user's tenant (defence in depth against misconfiguration).
    groups = tuple(sorted(g for g in raw_groups if g.split("/")[1] == tenant))

    role_names = set((claims.get("realm_access") or {}).get("roles", []) or [])
    roles = frozenset(Role(r) for r in role_names if r in Role._value2member_map_)
    if not roles:
        roles = frozenset({Role.VIEWER})  # least privilege by default

    return Principal(
        user_id=str(sub),
        tenant_id=str(tenant),
        email=str(claims.get("email", "")),
        name=str(claims.get("name") or claims.get("preferred_username") or ""),
        roles=roles,
        groups=groups,
    )


class TokenVerifier:
    def __init__(self, *, issuer: str, jwks_url: str, audience: str | None) -> None:
        self._issuer = issuer
        self._audience = audience
        # Only the key SET is cached (5 min), and an unknown kid triggers a refetch, so rotation
        # works. No per-key LRU (cache_keys): it never expires, so a key the IdP has removed
        # (rotated out, or revoked after a leak) would stay trusted until the process restarts.
        self._jwks = PyJWKClient(jwks_url, cache_keys=False, cache_jwk_set=True, lifespan=300)

    def _decode(self, token: str) -> dict[str, Any]:
        try:
            key = self._jwks.get_signing_key_from_jwt(token).key
            return jwt.decode(
                token,
                key,
                algorithms=["RS256", "ES256"],
                issuer=self._issuer,
                audience=self._audience,
                options={"require": ["exp", "iat", "sub"], "verify_aud": bool(self._audience)},
                leeway=30,
            )
        except jwt.PyJWTError as exc:
            raise AuthError(f"invalid token: {exc}") from exc
        except Exception as exc:  # JWKS fetch problems
            raise AuthError(f"cannot verify token: {exc}") from exc

    async def verify(self, token: str) -> Principal:
        claims = await asyncio.to_thread(self._decode, token)
        return principal_from_claims(claims)
