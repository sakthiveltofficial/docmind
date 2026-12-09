"""The real DocMind answer pipeline over the eval corpus, in process: the LangGraph turn
(guards, supervisor + agents over MCP, ACL re-check, writer, verifier) with the production
parser, chunker, embeddings and reranker. Shared by the DeepEval suite."""

from __future__ import annotations

from typing import Any

from query_api.deps import QueryDeps
from query_api.graph import build_graph
from rag_adapters.factory import build_llm
from rag_adapters.llm import ExtractiveLLM
from rag_core.services.authz import acl_fingerprint
from rag_core.services.guardrails import NoopPiiMasker

from eval.common import COLLECTION, SCOPES, build_index


class _NoCache:
    async def get_json(self, key: str) -> Any:
        return None

    async def set_json(self, key: str, value: Any, ttl_seconds: int) -> None:
        return None


class _AllowAll:  # the vector store's ACL pre-filter is the boundary under test
    async def readable(self, tenant_id: str, doc_ids: list[str], principals: Any) -> set[str]:
        return set(doc_ids)


class Pipeline:
    def __init__(self, deps: QueryDeps) -> None:
        self.deps = deps
        self.graph = build_graph()

    @classmethod
    async def create(cls, real_llm: bool = False) -> Pipeline:
        """real_llm: answer with the gateway model (LLM_GATEWAY_URL) instead of the
        deterministic offline model."""
        index = await build_index()
        # Evals measure grounding in the documents: the web research agent stays off.
        index.settings.tavily_api_key = None
        llm = (
            build_llm(index.settings.model_copy(update={"llm_provider": "gateway"}))
            if real_llm
            else ExtractiveLLM()
        )
        return cls(
            QueryDeps(
                settings=index.settings,
                retrieval=index.retrieval,
                dense=index.dense,
                llm=llm,
                cache=_NoCache(),
                acl=_AllowAll(),
                pii=NoopPiiMasker(),
                collection=COLLECTION,
                reranker_enabled=index.reranker is not None,
            )
        )

    async def ask(self, question: str, access: str = "tenant") -> dict[str, Any]:
        scope = SCOPES[access]
        turn = {
            "question": question,
            "history": [],
            "tenant_id": scope.tenant_id,
            "scope": scope,
            "acl_fp": acl_fingerprint(scope.principals),
            "index_version": 1,
            "timings": {},
        }
        return await self.graph.ainvoke(turn, config={"configurable": {"deps": self.deps}})
