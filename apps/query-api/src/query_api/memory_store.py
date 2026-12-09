"""Long-term memory stores: durable facts about the user ("works in finance", "prefers bullet
points"), shown in the right panel and added to every prompt.

    MEMORY_BACKEND=postgres   built in: the LLM extracts facts, Postgres stores them
    MEMORY_BACKEND=mem0       Mem0: extraction, de-duplication and updates by Mem0, stored in
                              Qdrant, embedded by the same local model as the documents

Whichever store is used, the same rules hold:
* memories come ONLY from the user's own messages, never from document text, so a memory can
  never carry a document's content past an ACL revocation;
* personal data (emails, phone numbers, keys) is masked or rejected before it is stored;
* memories are per user (and per tenant): one user's memories never reach another's prompt.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Protocol
from urllib.parse import urlparse

from rag_adapters.db import Database, repo
from rag_core.config import Settings
from rag_core.domain.models import Principal
from rag_core.ports import LLM, PiiMasker
from rag_core.prompts import MEM0_INSTRUCTIONS, build_memory_messages
from rag_core.services.memory import parse_memories
from rag_observability import get_logger

log = get_logger(__name__)


class DuplicateOrUnsafe(ValueError):
    """A manual memory that duplicates one we have, or looks like personal data / a secret."""


class MemoryStore(Protocol):
    async def list(self, p: Principal, limit: int) -> list[dict[str, Any]]: ...

    async def add(self, p: Principal, content: str) -> dict[str, Any]: ...

    async def delete(self, p: Principal, memory_id: str) -> bool: ...

    async def clear(self, p: Principal) -> int: ...

    async def learn(self, p: Principal, message: str, conversation_id: str, llm: LLM) -> int:
        """Learn durable facts from one user message (runs after the answer, off the hot path)."""
        ...


def _safe(content: str, existing: list[str]) -> str:
    """Same filter as automatic extraction: no duplicates, no emails/phones/keys."""
    accepted = parse_memories(json.dumps([content]), existing, max_new=1)
    if not accepted:
        raise DuplicateOrUnsafe(content)
    return accepted[0]


class PostgresMemoryStore:
    def __init__(self, db: Database, settings: Settings) -> None:
        self._db = db
        self._max = settings.memory_max_items

    async def list(self, p: Principal, limit: int) -> list[dict[str, Any]]:
        async with self._db.tenant_session(p.tenant_id) as s:
            return [m.to_dict() for m in await repo.list_memories(s, p.user_id, limit)]

    async def add(self, p: Principal, content: str) -> dict[str, Any]:
        async with self._db.tenant_session(p.tenant_id) as s:
            existing = [m.content for m in await repo.list_memories(s, p.user_id, 500)]
            m = await repo.add_memory(
                s,
                tenant_id=p.tenant_id,
                user_id=p.user_id,
                content=_safe(content, existing),
                source="manual",
                max_items=self._max,
            )
            return m.to_dict()

    async def delete(self, p: Principal, memory_id: str) -> bool:
        async with self._db.tenant_session(p.tenant_id) as s:
            return await repo.delete_memory(s, memory_id, p.user_id)

    async def clear(self, p: Principal) -> int:
        async with self._db.tenant_session(p.tenant_id) as s:
            return await repo.clear_memories(s, p.user_id)

    async def learn(self, p: Principal, message: str, conversation_id: str, llm: LLM) -> int:
        async with self._db.tenant_session(p.tenant_id) as s:
            existing = [m.content for m in await repo.list_memories(s, p.user_id, 200)]
        raw = await llm.complete(build_memory_messages(message, existing), 300)
        new = parse_memories(raw, existing)
        if new:
            async with self._db.tenant_session(p.tenant_id) as s:
                for content in new:
                    await repo.add_memory(
                        s,
                        tenant_id=p.tenant_id,
                        user_id=p.user_id,
                        content=content,
                        source="auto",
                        conversation_id=conversation_id,
                        max_items=self._max,
                    )
        return len(new)


class Mem0MemoryStore:
    """Mem0 (AsyncMemory) behind the same interface. Mem0 extracts facts with the LLM and
    decides per fact whether to add, update or delete a memory (its judgement: a new fact can
    sit next to an older one it does not consider contradicted)."""

    def __init__(
        self, settings: Settings, pii: PiiMasker, dim: int, memory: Any | None = None
    ) -> None:
        self._pii = pii
        self._dim = dim
        self._memory = memory  # injected in tests; built lazily otherwise
        self._settings = settings
        self._lock = asyncio.Lock()

    @staticmethod
    def config(s: Settings, dim: int) -> dict[str, Any]:
        qdrant = urlparse(s.qdrant_url)
        store: dict[str, Any] = {"collection_name": s.mem0_collection, "embedding_model_dims": dim}
        if s.qdrant_api_key:
            store.update(url=s.qdrant_url, api_key=s.qdrant_api_key)
        else:
            store.update(host=qdrant.hostname, port=qdrant.port or 6333)
        return {
            "llm": {
                "provider": "openai",  # the LiteLLM gateway speaks the OpenAI API
                "config": {
                    "model": s.llm_model,
                    "openai_base_url": f"{s.llm_gateway_url.rstrip('/')}/v1",
                    "api_key": s.llm_gateway_key,
                    "temperature": 0,
                },
            },
            "embedder": {"provider": "fastembed", "config": {"model": s.embedding_model}},
            "vector_store": {"provider": "qdrant", "config": store},
            "history_db_path": os.path.join(s.model_cache_dir, "mem0-history.db"),
            "custom_instructions": MEM0_INSTRUCTIONS,
        }

    async def _mem(self) -> Any:
        async with self._lock:
            if self._memory is None:
                os.environ.setdefault("MEM0_TELEMETRY", "False")
                os.environ.setdefault("FASTEMBED_CACHE_PATH", self._settings.model_cache_dir)
                from mem0 import AsyncMemory

                # from_config is synchronous and loads the embedding model: keep it off the loop
                self._memory = await asyncio.to_thread(
                    AsyncMemory.from_config, self.config(self._settings, self._dim)
                )
        return self._memory

    @staticmethod
    def _uid(p: Principal) -> str:
        return f"{p.tenant_id}:{p.user_id}"

    @staticmethod
    def _item(m: dict[str, Any]) -> dict[str, Any]:
        meta = m.get("metadata") or {}
        return {
            "id": m["id"],
            "content": m.get("memory", ""),
            "source": meta.get("source", "auto"),
            "conversation_id": meta.get("conversation_id"),
            "created_at": m.get("created_at"),
        }

    async def list(self, p: Principal, limit: int) -> list[dict[str, Any]]:
        mem = await self._mem()
        res = await mem.get_all(filters={"user_id": self._uid(p)}, top_k=limit)
        rows = res.get("results", res) if isinstance(res, dict) else res
        return [self._item(m) for m in rows][:limit]

    async def add(self, p: Principal, content: str) -> dict[str, Any]:
        existing = [m["content"] for m in await self.list(p, 500)]
        text = _safe(content, existing)
        mem = await self._mem()
        res = await mem.add(
            [{"role": "user", "content": text}],
            user_id=self._uid(p),
            metadata={"source": "manual"},
            infer=False,  # store exactly what the user typed
        )
        made = (res.get("results") or [{}])[0]
        return {
            "id": made.get("id", ""),
            "content": text,
            "source": "manual",
            "conversation_id": None,
            "created_at": None,
        }

    async def delete(self, p: Principal, memory_id: str) -> bool:
        mem = await self._mem()
        found = await mem.get(memory_id)
        if not found or found.get("user_id") != self._uid(p):  # never delete another user's
            return False
        await mem.delete(memory_id)
        return True

    async def clear(self, p: Principal) -> int:
        count = len(await self.list(p, 10_000))
        await (await self._mem()).delete_all(user_id=self._uid(p))
        return count

    async def learn(self, p: Principal, message: str, conversation_id: str, llm: LLM) -> int:
        mem = await self._mem()
        res = await mem.add(
            # only the user's own words, with personal data masked before it leaves
            [{"role": "user", "content": self._pii.mask(message)}],
            user_id=self._uid(p),
            metadata={"source": "auto", "conversation_id": conversation_id},
        )
        return len(res.get("results") or [])


def build_memory_store(settings: Settings, db: Database, pii: PiiMasker, dim: int) -> MemoryStore:
    if settings.memory_backend == "mem0":
        return Mem0MemoryStore(settings, pii, dim)
    return PostgresMemoryStore(db, settings)
