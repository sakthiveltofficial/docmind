"""Shared wiring for the agent services: settings, LLMs and the retrieval stack."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from rag_adapters.factory import build_dense, build_llms, build_reranker, build_sparse
from rag_adapters.vectorstore import QdrantVectorStore
from rag_core.config import Settings, get_settings
from rag_core.ports import LLM
from rag_core.services.ids import collection_name
from rag_core.services.retrieval import RetrievalConfig, RetrievalService
from rag_observability import configure_logging

logging.getLogger("mcp.server.lowlevel.server").setLevel(logging.WARNING)


def settings_for(service: str) -> Settings:
    s = get_settings()
    configure_logging(service, s.log_level)
    return s


class LLMs:
    """The gateway models by alias; a task names the one the user picked."""

    def __init__(self, settings: Settings) -> None:
        self._all = build_llms(settings)
        self._default = self._all.get(settings.llm_model) or next(iter(self._all.values()))

    def get(self, alias: str) -> LLM:
        return self._all.get(alias) or self._default


@dataclass
class Retrieval:
    service: RetrievalService
    collection: str


async def build_retrieval(s: Settings) -> Retrieval:
    """The same hybrid search + rerank stack query-api uses, for the docs MCP server."""
    store = QdrantVectorStore(s.qdrant_url, s.qdrant_api_key, s.hnsw_ef)
    dense = await asyncio.to_thread(build_dense, s, None)
    sparse = await asyncio.to_thread(build_sparse, s)
    reranker = await asyncio.to_thread(build_reranker, s)
    service = RetrievalService(
        dense=dense,
        sparse=sparse,
        store=store,
        reranker=reranker,
        config=RetrievalConfig(
            top_k_dense=s.top_k_dense,
            top_k_sparse=s.top_k_sparse,
            rrf_k=s.rrf_k,
            rerank_candidates=s.rerank_candidates,
            rerank_top_n=s.rerank_top_n,
        ),
    )
    return Retrieval(service, collection_name(dense.model_id, dense.dim))
