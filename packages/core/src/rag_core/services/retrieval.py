"""Retrieval pipeline: hybrid (dense + sparse) -> RRF fusion -> cross-encoder rerank.

Each stage is kept separately in the result so the eval harness can measure
recall@k / MRR / nDCG per stage and prove every component earns its place.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from rag_core.domain.models import AccessScope, RetrievedChunk, SparseVec
from rag_core.ports import DenseEmbedder, Reranker, SparseEmbedder, VectorStore
from rag_core.services.rrf import reciprocal_rank_fusion

Mode = Literal["dense", "sparse", "hybrid", "rerank"]


@dataclass(slots=True)
class RetrievalConfig:
    top_k_dense: int = 40
    top_k_sparse: int = 40
    rrf_k: int = 60
    rerank_candidates: int = 30
    rerank_top_n: int = 8


@dataclass(slots=True)
class RetrievalResult:
    dense: list[RetrievedChunk] = field(default_factory=list)
    sparse: list[RetrievedChunk] = field(default_factory=list)
    fused: list[RetrievedChunk] = field(default_factory=list)
    reranked: list[RetrievedChunk] = field(default_factory=list)
    query_vector: list[float] | None = None

    def final(self, mode: Mode = "rerank") -> list[RetrievedChunk]:
        return {
            "dense": self.dense,
            "sparse": self.sparse,
            "hybrid": self.fused,
            "rerank": self.reranked,
        }[mode]


class RetrievalService:
    def __init__(
        self,
        *,
        dense: DenseEmbedder,
        sparse: SparseEmbedder,
        store: VectorStore,
        reranker: Reranker | None,
        config: RetrievalConfig,
    ) -> None:
        self._dense = dense
        self._sparse = sparse
        self._store = store
        self._reranker = reranker
        self._cfg = config

    async def read(
        self, scope: AccessScope, collection: str, limit: int, doc_id: str | None = None
    ) -> list[RetrievedChunk]:
        """Whole-document access for agents, under the same access scope as search."""
        return await self._store.scroll(collection, scope, limit, doc_id=doc_id)

    async def embed_query(self, query: str) -> tuple[list[float], SparseVec]:
        dense, sparse = await asyncio.gather(
            self._dense.embed_query(query), self._sparse.embed_query(query)
        )
        return dense, sparse

    async def retrieve(
        self,
        query: str,
        scope: AccessScope,
        collection: str,
        mode: Mode = "rerank",
        query_vector: list[float] | None = None,
    ) -> RetrievalResult:
        if query_vector is None:
            dvec, svec = await self.embed_query(query)
        else:
            dvec, svec = query_vector, await self._sparse.embed_query(query)

        # The ACL/tenant filter is applied INSIDE the vector search (pre-filtering):
        # unauthorised chunks are never loaded, and top-k is top-k of what you may see.
        dense_hits, sparse_hits = await asyncio.gather(
            self._store.search_dense(collection, dvec, scope, self._cfg.top_k_dense),
            self._store.search_sparse(collection, svec, scope, self._cfg.top_k_sparse),
        )
        result = RetrievalResult(dense=dense_hits, sparse=sparse_hits, query_vector=dvec)

        by_id: dict[str, RetrievedChunk] = {c.point_id: c for c in [*sparse_hits, *dense_hits]}
        fused = reciprocal_rank_fusion(
            [[c.point_id for c in dense_hits], [c.point_id for c in sparse_hits]],
            k=self._cfg.rrf_k,
        )
        result.fused = [by_id[pid].model_copy(update={"score": s}) for pid, s in fused]

        if mode in ("dense", "sparse", "hybrid"):
            return result
        result.reranked = await self._rerank(query, result.fused[: self._cfg.rerank_candidates])
        return result

    async def _rerank(
        self, query: str, candidates: Sequence[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        if self._reranker is None:
            return list(candidates[: self._cfg.rerank_top_n])
        scores = await self._reranker.rerank(query, [c.text for c in candidates])
        ranked = sorted(
            (
                c.model_copy(update={"score": float(s)})
                for c, s in zip(candidates, scores, strict=True)
            ),
            key=lambda c: c.score,
            reverse=True,
        )
        return ranked[: self._cfg.rerank_top_n]
