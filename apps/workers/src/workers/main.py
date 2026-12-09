"""Worker entrypoint. ONE image, one process per stage:

    python -m workers parser | chunker | embedder | indexer | relay
    python -m workers bootstrap   # create Kafka topics + bucket (idempotent)
    python -m workers warmup      # download models into the shared cache volume

Scale a stage independently:  docker compose up --scale worker-embedder=4
"""

from __future__ import annotations

import argparse
import asyncio
import signal
from contextlib import suppress

from rag_adapters.cache import RedisStore
from rag_adapters.db import Database
from rag_adapters.events import KafkaPublisher, ensure_topics
from rag_adapters.factory import (
    build_blob,
    build_chunker,
    build_dense,
    build_parser,
    build_reranker,
    build_sparse,
)
from rag_adapters.vectorstore import QdrantVectorStore
from rag_core.config import get_settings
from rag_core.domain import Topics
from rag_observability import configure_logging, configure_tracing, get_logger

from workers.deps import WorkerDeps
from workers.relay import run_relay
from workers.runtime import Stage, run_stage

STAGES = ("parser", "chunker", "embedder", "indexer", "relay")
log = get_logger(__name__)


def _install_signal_handlers(stop: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        with suppress(NotImplementedError):  # not available on Windows
            loop.add_signal_handler(sig, stop.set)


def _build_stage(name: str, deps: WorkerDeps) -> Stage:
    s = deps.settings
    if name == "parser":
        from workers.stages.parser import ParserStage

        return ParserStage(deps, build_parser(s))
    if name == "chunker":
        from workers.stages.chunker import ChunkerStage

        dense = build_dense(s) if s.chunk_strategy == "semantic" else None
        return ChunkerStage(deps, build_chunker(s, dense))
    if name == "embedder":
        from workers.stages.embedder import EmbedderStage

        return EmbedderStage(
            deps, build_dense(s, deps.redis.rb), build_sparse(s), s.embedding_batch_size
        )
    if name == "indexer":
        from workers.stages.indexer import IndexerStage

        return IndexerStage(deps, QdrantVectorStore(s.qdrant_url, s.qdrant_api_key, s.hnsw_ef))
    raise ValueError(name)


async def _run(name: str) -> None:
    settings = get_settings()
    configure_logging(f"worker-{name}", settings.log_level)
    configure_tracing(f"worker-{name}", settings.otel_exporter_otlp_endpoint)

    deps = WorkerDeps(
        settings=settings,
        db=Database(settings.database_url, pool_size=5),
        redis=RedisStore(settings.redis_url),
        publisher=KafkaPublisher(settings.kafka_bootstrap),
        blob=build_blob(settings),
    )
    stop = asyncio.Event()
    _install_signal_handlers(stop)
    await deps.publisher.start()
    try:
        if name == "relay":
            await run_relay(deps, stop)
        else:
            await run_stage(_build_stage(name, deps), deps, stop)
    finally:
        await deps.publisher.stop()
        await deps.redis.close()
        await deps.db.dispose()


async def _bootstrap() -> None:
    settings = get_settings()
    configure_logging("bootstrap", settings.log_level)
    await ensure_topics(settings.kafka_bootstrap, Topics.all(), settings.kafka_topic_partitions)
    build_blob(settings).ensure_bucket()
    log.info("bootstrap_done", topics=Topics.all(), partitions=settings.kafka_topic_partitions)


def _warmup() -> None:
    """Download models once into the shared volume so replicas don't race to fetch them."""
    settings = get_settings()
    configure_logging("warmup", settings.log_level)
    from rag_core.services.tokens import count_tokens

    count_tokens("warm the tokenizer cache")
    if settings.embedding_provider == "fastembed":
        build_dense(settings)
    build_sparse(settings)
    if settings.reranker_provider == "fastembed":
        build_reranker(settings)
    if settings.chunk_strategy == "docling":
        from pathlib import Path

        from docling.utils.model_downloader import download_models

        # Layout + table-structure models only (+ OCR if enabled), into the shared cache
        # that DoclingParser reads (`<model_cache_dir>/docling`).
        download_models(
            Path(settings.model_cache_dir) / "docling",
            with_layout=True,
            with_tableformer=True,
            with_rapidocr=settings.docling_ocr,
            with_form_field_classifier=False,
            with_code_formula=False,
            with_picture_classifier=False,
        )
    log.info("warmup_done", embedding=settings.embedding_model, reranker=settings.reranker_model)


def cli() -> None:
    parser = argparse.ArgumentParser(prog="workers")
    parser.add_argument("command", choices=[*STAGES, "bootstrap", "warmup"])
    args = parser.parse_args()
    if args.command == "warmup":
        _warmup()
    elif args.command == "bootstrap":
        asyncio.run(_bootstrap())
    else:
        asyncio.run(_run(args.command))


if __name__ == "__main__":
    cli()
