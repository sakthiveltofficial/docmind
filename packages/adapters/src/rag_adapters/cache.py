"""Redis: answer cache, rate limiting, one-shot flags and the live document-status bus."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import redis.asyncio as redis


class RedisStore:
    def __init__(self, url: str) -> None:
        self.r = redis.from_url(url, decode_responses=True)
        self.rb = redis.from_url(url, decode_responses=False)  # binary values (vectors)

    async def close(self) -> None:
        await self.r.aclose()
        await self.rb.aclose()

    async def ping(self) -> bool:
        return bool(await self.r.ping())

    # ---------------------------------------------------------------- json cache
    async def get_json(self, key: str) -> Any | None:
        raw = await self.r.get(key)
        return json.loads(raw) if raw else None

    async def set_json(self, key: str, value: Any, ttl_seconds: int) -> None:
        await self.r.set(key, json.dumps(value), ex=ttl_seconds)

    async def once(self, key: str, ttl_seconds: int) -> bool:
        """True the first time within the TTL (used to throttle user upserts)."""
        return bool(await self.r.set(key, "1", ex=ttl_seconds, nx=True))

    # ---------------------------------------------------------------- rate limiting
    async def allow(self, key: str, limit: int, window_seconds: int = 60) -> bool:
        """Fixed-window counter. Simple and good enough per tenant/user; a sliding window
        or token bucket (Lua) is the upgrade if burst fairness matters."""
        pipe = self.r.pipeline(transaction=True)
        pipe.incr(key)
        pipe.expire(key, window_seconds, nx=True)
        count, _ = await pipe.execute()
        return int(count) <= limit

    # ---------------------------------------------------------------- status bus
    @staticmethod
    def _status_channel(tenant_id: str) -> str:
        return f"doc-status:{tenant_id}"

    async def publish_status(self, tenant_id: str, payload: dict[str, Any]) -> None:
        await self.r.publish(self._status_channel(tenant_id), json.dumps(payload))

    async def subscribe_status(self, tenant_id: str) -> AsyncIterator[dict[str, Any]]:
        pubsub = self.r.pubsub()
        await pubsub.subscribe(self._status_channel(tenant_id))
        try:
            async for msg in pubsub.listen():
                if msg.get("type") == "message":
                    yield json.loads(msg["data"])
        finally:
            await pubsub.unsubscribe()
            await pubsub.aclose()
