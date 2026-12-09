"""Query API: permission-aware RAG chat. Stateless; scale with replicas."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from rag_adapters.auth import TokenVerifier
from rag_adapters.cache import RedisStore
from rag_adapters.db import Database
from rag_adapters.factory import (
    build_dense,
    build_llms,
    build_pii_masker,
    build_reranker,
    build_sparse,
)
from rag_adapters.vectorstore import ConversationRecall, QdrantVectorStore, SemanticAnswerCache
from rag_core.config import get_settings
from rag_core.services.ids import collection_name
from rag_core.services.retrieval import RetrievalConfig, RetrievalService
from rag_observability import configure_logging, configure_tracing, get_logger
from rag_observability.asgi import RequestContextMiddleware
from rag_observability.llm_tracing import LLMTracer

from query_api.agents.runtime import TemporalRuntime
from query_api.deps import PostgresAclChecker, QueryDeps
from query_api.graph import build_graph_with_checkpoints
from query_api.memory_store import build_memory_store
from query_api.routes import chat, profile, projects
from query_api.state import AppState

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    s = get_settings()
    configure_logging("query-api", s.log_level)
    configure_tracing("query-api", s.otel_exporter_otlp_endpoint)

    db = Database(s.database_url, s.db_pool_size)
    redis = RedisStore(s.redis_url)
    store = QdrantVectorStore(s.qdrant_url, s.qdrant_api_key, s.hnsw_ef)
    # Model loading is CPU-heavy; keep it off the event loop.
    dense = await asyncio.to_thread(build_dense, s, redis.rb)
    sparse = await asyncio.to_thread(build_sparse, s)
    reranker = await asyncio.to_thread(build_reranker, s)
    llms = build_llms(s)
    default_llm = llms.get(s.llm_model) or next(iter(llms.values()))

    retrieval = RetrievalService(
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
    deps = QueryDeps(
        settings=s,
        retrieval=retrieval,
        dense=dense,
        llm=default_llm,
        cache=redis,
        acl=PostgresAclChecker(db),
        pii=build_pii_masker(s),
        collection=collection_name(dense.model_id, dense.dim),
        reranker_enabled=reranker is not None,
        semcache=SemanticAnswerCache(store, dense.model_id, dense.dim)
        if s.semantic_cache_enabled
        else None,
        agent_runtime=TemporalRuntime(s) if s.agent_runtime == "temporal" else None,
        recall=ConversationRecall(store, dense.model_id, dense.dim) if s.recall_enabled else None,
    )
    app.state.ctx = AppState(
        settings=s,
        db=db,
        redis=redis,
        verifier=TokenVerifier(
            issuer=s.oidc_issuer, jwks_url=s.oidc_jwks_url, audience=s.oidc_audience
        ),
        deps=deps,
        llms=llms,
        llm_tracer=LLMTracer(s.langfuse_public_key, s.langfuse_secret_key, s.langfuse_host),
        graph=await build_graph_with_checkpoints(s),
        memory=build_memory_store(s, db, deps.pii, dense.dim),
    )
    log.info(
        "query_api_ready",
        collection=deps.collection,
        agent_runtime=s.agent_runtime,
        models=list(llms),
        reranker=getattr(reranker, "model_id", None),
    )
    yield
    app.state.ctx.llm_tracer.flush()
    await store.close()
    await redis.close()
    await db.dispose()


def create_app() -> FastAPI:
    app = FastAPI(title="Chat With Docs - Query API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(RequestContextMiddleware)
    app.include_router(chat.router)
    app.include_router(projects.router)
    app.include_router(profile.router)

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", include_in_schema=False)
    async def readyz() -> JSONResponse:
        st: AppState = app.state.ctx
        try:
            await st.db.ping()
            await st.redis.ping()
        except Exception as exc:
            return JSONResponse({"status": "unavailable", "error": str(exc)}, status_code=503)
        return JSONResponse({"status": "ready"})

    FastAPIInstrumentor.instrument_app(app, excluded_urls="healthz,readyz")
    return app


app = create_app()
