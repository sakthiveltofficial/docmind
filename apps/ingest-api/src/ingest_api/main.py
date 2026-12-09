"""Ingest API: document upload, status, sharing, deletion. Stateless; scale with replicas."""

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
from rag_adapters.factory import build_blob
from rag_core.config import get_settings
from rag_observability import configure_logging, configure_tracing, get_logger
from rag_observability.asgi import RequestContextMiddleware

from ingest_api.routes import documents, identity
from ingest_api.state import AppState

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging("ingest-api", settings.log_level)
    configure_tracing("ingest-api", settings.otel_exporter_otlp_endpoint)
    blob = build_blob(settings)
    try:
        await asyncio.to_thread(blob.ensure_bucket)
    except Exception as exc:
        log.warning("bucket_check_failed", error=str(exc))
    state = AppState(
        settings=settings,
        db=Database(settings.database_url, settings.db_pool_size),
        redis=RedisStore(settings.redis_url),
        blob=blob,
        verifier=TokenVerifier(
            issuer=settings.oidc_issuer,
            jwks_url=settings.oidc_jwks_url,
            audience=settings.oidc_audience,
        ),
    )
    app.state.ctx = state
    yield
    await state.redis.close()
    await state.db.dispose()


def create_app() -> FastAPI:
    app = FastAPI(title="Chat With Docs - Ingest API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(RequestContextMiddleware)
    app.include_router(documents.router)
    app.include_router(identity.router)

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
