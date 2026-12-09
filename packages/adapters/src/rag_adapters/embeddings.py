"""Embedding adapters.

Default is open source and runs on CPU in-process (FastEmbed / ONNX):
  dense  : BAAI/bge-small-en-v1.5 (384-d)  - swap to bge-m3, nomic, ... via EMBEDDING_MODEL
  sparse : Qdrant/bm25                     - keyword signal for hybrid search
Proprietary models (OpenAI, Cohere, Voyage, Gemini...) go through the LiteLLM gateway
(EMBEDDING_PROVIDER=gateway). Changing the dense model requires a re-index.
"""

from __future__ import annotations

import asyncio
import struct
from collections.abc import Sequence
from typing import Any

from openai import AsyncOpenAI, OpenAI
from rag_core.domain.models import SparseVec
from rag_core.services.cache_keys import chunk_embedding_key, query_embedding_key


class FastEmbedDense:
    def __init__(self, model: str, cache_dir: str | None = None) -> None:
        from fastembed import TextEmbedding

        self._name = model
        self._m = TextEmbedding(model_name=model, cache_dir=cache_dir)
        self._dim = len(next(iter(self._m.embed(["dimension probe"]))))

    @property
    def model_id(self) -> str:
        return self._name

    @property
    def dim(self) -> int:
        return self._dim

    def embed_sync(self, texts: Sequence[str]) -> list[list[float]]:
        return [v.tolist() for v in self._m.embed(list(texts), batch_size=32)]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        # CPU-bound ONNX inference: run off the event loop.
        return await asyncio.to_thread(self.embed_sync, texts)

    async def embed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(lambda: next(iter(self._m.query_embed(text))).tolist())


class FastEmbedSparse:
    def __init__(self, model: str = "Qdrant/bm25", cache_dir: str | None = None) -> None:
        from fastembed import SparseTextEmbedding

        self._name = model
        self._m = SparseTextEmbedding(model_name=model, cache_dir=cache_dir)

    @property
    def model_id(self) -> str:
        return self._name

    @staticmethod
    def _conv(e: Any) -> SparseVec:
        return SparseVec(indices=e.indices.tolist(), values=e.values.tolist())

    async def embed_documents(self, texts: Sequence[str]) -> list[SparseVec]:
        return await asyncio.to_thread(lambda: [self._conv(e) for e in self._m.embed(list(texts))])

    async def embed_query(self, text: str) -> SparseVec:
        return await asyncio.to_thread(lambda: self._conv(next(iter(self._m.query_embed(text)))))


class GatewayDense:
    """Any embedding model behind the LiteLLM gateway (OpenAI-compatible /embeddings)."""

    def __init__(self, *, base_url: str, api_key: str, model: str, dim: int) -> None:
        self._name = model
        self._dim = dim
        self._a = AsyncOpenAI(base_url=f"{base_url.rstrip('/')}/v1", api_key=api_key, max_retries=3)
        self._s = OpenAI(base_url=f"{base_url.rstrip('/')}/v1", api_key=api_key, max_retries=3)

    @property
    def model_id(self) -> str:
        return self._name

    @property
    def dim(self) -> int:
        return self._dim

    def embed_sync(self, texts: Sequence[str]) -> list[list[float]]:
        res = self._s.embeddings.create(model=self._name, input=list(texts))
        return [d.embedding for d in sorted(res.data, key=lambda d: d.index)]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        res = await self._a.embeddings.create(model=self._name, input=list(texts))
        return [d.embedding for d in sorted(res.data, key=lambda d: d.index)]

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]


def _pack(vec: Sequence[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


def _unpack(raw: bytes) -> list[float]:
    return list(struct.unpack(f"{len(raw) // 4}f", raw))


class CachedDenseEmbedder:
    """Decorator adding a Redis embedding cache (content-hash keyed).

    Re-uploads, duplicate documents and shared boilerplate (headers, disclaimers) are
    embedded once; repeated questions skip the query-embedding call.
    """

    def __init__(self, inner: Any, redis_binary: Any, ttl_seconds: int) -> None:
        self._inner = inner
        self._r = redis_binary
        self._ttl = ttl_seconds
        self.hits = 0
        self.misses = 0

    @property
    def model_id(self) -> str:
        return self._inner.model_id

    @property
    def dim(self) -> int:
        return self._inner.dim

    def embed_sync(self, texts: Sequence[str]) -> list[list[float]]:
        return self._inner.embed_sync(texts)

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        keys = [chunk_embedding_key(self.model_id, t) for t in texts]
        cached = await self._r.mget(keys)
        out: list[list[float] | None] = [_unpack(c) if c else None for c in cached]
        missing = [i for i, v in enumerate(out) if v is None]
        self.hits += len(texts) - len(missing)
        self.misses += len(missing)
        if missing:
            fresh = await self._inner.embed_documents([texts[i] for i in missing])
            pipe = self._r.pipeline(transaction=False)
            for i, vec in zip(missing, fresh, strict=True):
                out[i] = vec
                pipe.set(keys[i], _pack(vec), ex=self._ttl)
            await pipe.execute()
        return [v for v in out if v is not None]

    async def embed_query(self, text: str) -> list[float]:
        key = query_embedding_key(self.model_id, text)
        raw = await self._r.get(key)
        if raw:
            return _unpack(raw)
        vec = await self._inner.embed_query(text)
        await self._r.set(key, _pack(vec), ex=self._ttl)
        return vec
