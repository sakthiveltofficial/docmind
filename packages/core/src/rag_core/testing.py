"""In-memory fakes of the core ports, used by unit tests in every package (no Docker needed)."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import AsyncIterator, Sequence

from rag_core.domain.models import AccessScope, IndexedPoint, RetrievedChunk, SparseVec
from rag_core.ports import LLMDelta, LLMUsage

_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class HashDenseEmbedder:
    """Bag-of-words hashed into a small vector: similar texts -> similar vectors."""

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim
        self.calls = 0

    @property
    def model_id(self) -> str:
        return "fake-dense"

    @property
    def dim(self) -> int:
        return self._dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self._dim
        for t in _tokens(text):
            v[int(hashlib.md5(t.encode()).hexdigest(), 16) % self._dim] += 1.0  # noqa: S324
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vec(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class HashSparseEmbedder:
    @property
    def model_id(self) -> str:
        return "fake-sparse"

    def _vec(self, text: str) -> SparseVec:
        counts: dict[int, float] = {}
        for t in _tokens(text):
            i = int(hashlib.md5(t.encode()).hexdigest(), 16) % 100_000  # noqa: S324
            counts[i] = counts.get(i, 0.0) + 1.0
        return SparseVec(indices=list(counts), values=list(counts.values()))

    async def embed_documents(self, texts: Sequence[str]) -> list[SparseVec]:
        return [self._vec(t) for t in texts]

    async def embed_query(self, text: str) -> SparseVec:
        return self._vec(text)


class OverlapReranker:
    @property
    def model_id(self) -> str:
        return "fake-reranker"

    async def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        q = set(_tokens(query))
        return [len(q & set(_tokens(t))) / (len(q) or 1) for t in texts]


class InMemoryVectorStore:
    """Implements the same pre-filter semantics as the Qdrant adapter."""

    def __init__(self) -> None:
        self.collections: dict[str, dict[str, IndexedPoint]] = {}

    async def ensure_collection(self, name: str, dim: int) -> None:
        self.collections.setdefault(name, {})

    async def upsert(self, name: str, points: Sequence[IndexedPoint]) -> None:
        col = self.collections.setdefault(name, {})
        for p in points:
            col[p.point_id] = p

    def _visible(self, name: str, scope: AccessScope) -> list[IndexedPoint]:
        return [
            p
            for p in self.collections.get(name, {}).values()
            if p.payload["tenant_id"] == scope.tenant_id
            and not scope.principals.isdisjoint(p.payload["acl"])  # type: ignore[arg-type]
        ]

    @staticmethod
    def _to_chunk(p: IndexedPoint, score: float) -> RetrievedChunk:
        pl = p.payload
        return RetrievedChunk(
            point_id=p.point_id,
            doc_id=str(pl["doc_id"]),
            text=str(pl["text"]),
            filename=str(pl.get("filename", "")),
            page=pl.get("page"),  # type: ignore[arg-type]
            section=pl.get("section"),  # type: ignore[arg-type]
            score=score,
            acl=list(pl["acl"]),  # type: ignore[call-overload]
            chunk_index=pl.get("chunk_index"),  # type: ignore[arg-type]
        )

    async def scroll(self, name, scope, limit, doc_id=None):
        pts = [
            p for p in self._visible(name, scope) if doc_id is None or p.payload["doc_id"] == doc_id
        ]
        out = [self._to_chunk(p, 0.0) for p in pts]
        out.sort(key=lambda c: (c.filename, c.doc_id, c.chunk_index or 0))
        return out[:limit]

    async def search_dense(self, name, vector, scope, limit):
        scored = [
            (sum(a * b for a, b in zip(vector, p.dense, strict=True)), p)
            for p in self._visible(name, scope)
        ]
        scored.sort(key=lambda s: s[0], reverse=True)
        return [self._to_chunk(p, s) for s, p in scored[:limit] if s > 0]

    async def search_sparse(self, name, vector, scope, limit):
        q = dict(zip(vector.indices, vector.values, strict=True))
        scored = []
        for p in self._visible(name, scope):
            d = dict(zip(p.sparse.indices, p.sparse.values, strict=True))
            s = sum(v * d.get(i, 0.0) for i, v in q.items())
            if s > 0:
                scored.append((s, p))
        scored.sort(key=lambda s: s[0], reverse=True)
        return [self._to_chunk(p, s) for s, p in scored[:limit]]

    async def set_acl(self, name, tenant_id, doc_id, acl):
        for p in self.collections.get(name, {}).values():
            if p.payload["tenant_id"] == tenant_id and p.payload["doc_id"] == doc_id:
                p.payload["acl"] = list(acl)

    async def delete_document(self, name, tenant_id, doc_id, keep_version=None):
        col = self.collections.get(name, {})
        for pid in [
            pid
            for pid, p in col.items()
            if p.payload["tenant_id"] == tenant_id
            and p.payload["doc_id"] == doc_id
            and (keep_version is None or p.payload["version"] != keep_version)
        ]:
            del col[pid]


class ScriptedLLM:
    """Returns a fixed answer, streamed word by word."""

    def __init__(self, answer: str = "Refunds are issued within 14 days [1].") -> None:
        self.answer = answer
        self.calls: list[list[dict[str, str]]] = []

    @property
    def model_id(self) -> str:
        return "scripted"

    async def stream(self, messages, max_tokens) -> AsyncIterator[LLMDelta]:
        self.calls.append(messages)
        for w in self.answer.split(" "):
            yield LLMDelta(text=w + " ")
        yield LLMDelta(usage=LLMUsage(input_tokens=100, output_tokens=len(self.answer.split())))

    async def complete(self, messages, max_tokens) -> str:
        self.calls.append(messages)
        return messages[-1]["content"].split("Latest message:")[-1].split("\n")[0].strip()

    async def call_tools(self, messages, tools, max_tokens):
        from rag_core.services.agent_protocol import offline_tool_turn

        self.calls.append(messages)
        return offline_tool_turn(messages, tools)
