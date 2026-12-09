"""Everything a chat turn needs, passed to graph nodes via the LangGraph RunnableConfig.
Tests build this with in-memory fakes; production builds it in main.lifespan."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from rag_core.config import Settings
from rag_core.ports import LLM, DenseEmbedder, PiiMasker
from rag_core.services.retrieval import RetrievalService


class AnswerCache(Protocol):
    async def get_json(self, key: str) -> Any | None: ...

    async def set_json(self, key: str, value: Any, ttl_seconds: int) -> None: ...


class AclChecker(Protocol):
    async def readable(
        self, tenant_id: str, doc_ids: list[str], principals: frozenset[str]
    ) -> set[str]: ...


@dataclass
class QueryDeps:
    settings: Settings
    retrieval: RetrievalService
    dense: DenseEmbedder
    llm: LLM
    cache: AnswerCache
    acl: AclChecker
    pii: PiiMasker
    collection: str
    reranker_enabled: bool
    semcache: Any | None = None  # SemanticAnswerCache
    recall: Any | None = None  # ConversationRecall (compacted turns, searchable)
    agent_runtime: Any | None = None  # TemporalRuntime when AGENT_RUNTIME=temporal


class PostgresAclChecker:
    """Post-retrieval re-check against the source of truth (closes the window between a
    revocation in Postgres and its propagation to the vector index)."""

    def __init__(self, db: Any) -> None:
        self._db = db

    async def readable(
        self, tenant_id: str, doc_ids: list[str], principals: frozenset[str]
    ) -> set[str]:
        from rag_adapters.db import repo

        async with self._db.tenant_session(tenant_id) as s:
            return await repo.readable_doc_ids(s, doc_ids, principals)
