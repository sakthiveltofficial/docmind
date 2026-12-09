"""Composition helpers: build adapters from Settings. The only place that maps config
strings ("fastembed", "gateway", ...) to concrete classes."""

from __future__ import annotations

from typing import Any

from rag_core.config import Settings
from rag_core.ports import LLM, Chunker, Parser, PiiMasker, Reranker, SparseEmbedder
from rag_core.services.guardrails import NoopPiiMasker, RegexPiiMasker


def build_dense(settings: Settings, redis_binary: Any | None = None) -> Any:
    if settings.embedding_provider == "gateway":
        if not settings.embedding_dim:
            raise ValueError("EMBEDDING_DIM is required when EMBEDDING_PROVIDER=gateway")
        from rag_adapters.embeddings import GatewayDense

        inner: Any = GatewayDense(
            base_url=settings.llm_gateway_url,
            api_key=settings.llm_gateway_key,
            model=settings.embedding_model,
            dim=settings.embedding_dim,
        )
    else:
        from rag_adapters.embeddings import FastEmbedDense

        inner = FastEmbedDense(settings.embedding_model, cache_dir=settings.model_cache_dir)
    if redis_binary is None:
        return inner
    from rag_adapters.embeddings import CachedDenseEmbedder

    return CachedDenseEmbedder(inner, redis_binary, settings.embedding_cache_ttl_seconds)


def build_sparse(settings: Settings) -> SparseEmbedder:
    from rag_adapters.embeddings import FastEmbedSparse

    return FastEmbedSparse(settings.sparse_model, cache_dir=settings.model_cache_dir)


def build_reranker(settings: Settings) -> Reranker | None:
    if settings.reranker_provider == "none":
        return None
    if settings.reranker_provider == "gateway":
        from rag_adapters.rerankers import GatewayReranker

        return GatewayReranker(
            base_url=settings.llm_gateway_url,
            api_key=settings.llm_gateway_key,
            model=settings.reranker_model,
        )
    from rag_adapters.rerankers import FastEmbedReranker

    return FastEmbedReranker(settings.reranker_model, cache_dir=settings.model_cache_dir)


def build_llm(settings: Settings, model: str | None = None) -> LLM:
    if settings.llm_provider == "fake":
        from rag_adapters.llm import ExtractiveLLM

        return ExtractiveLLM()
    from rag_adapters.llm import GatewayLLM

    return GatewayLLM(
        base_url=settings.llm_gateway_url,
        api_key=settings.llm_gateway_key,
        model=model or settings.llm_model,
        timeout=settings.llm_timeout_seconds,
    )


def build_llms(settings: Settings) -> dict[str, LLM]:
    """One client per allowed model alias (users switch per request from the UI)."""
    if settings.llm_provider == "fake":
        llm = build_llm(settings)
        return {llm.model_id: llm}
    return {m: build_llm(settings, m) for m in settings.llm_model_list}


def build_pii_masker(settings: Settings) -> PiiMasker:
    if settings.pii_masking == "presidio":
        from rag_adapters.pii import PresidioPiiMasker

        return PresidioPiiMasker()
    if settings.pii_masking == "regex":
        return RegexPiiMasker()
    return NoopPiiMasker()


def build_chunker(settings: Settings, dense: Any | None = None) -> Chunker:
    from rag_adapters.chunking import (
        SemanticChunker,
        StructureAwareChunker,
        embedder_token_counter,
    )

    sizes: dict[str, Any] = {
        "min_tokens": settings.chunk_min_tokens,
        "embed_max_tokens": settings.embed_max_tokens,
        "counter": embedder_token_counter(settings.embedding_model, settings.model_cache_dir),
    }
    if settings.chunk_strategy == "docling":
        from rag_adapters.docling_backend import DoclingChunker

        return DoclingChunker(
            settings.chunk_size_tokens,
            min_tokens=settings.chunk_min_tokens,
            embed_max_tokens=settings.embed_max_tokens,
            embedding_model=settings.embedding_model,
            cache_dir=settings.model_cache_dir,
            fallback=StructureAwareChunker(
                settings.chunk_size_tokens, settings.chunk_overlap_tokens, **sizes
            ),
        )
    if settings.chunk_strategy == "semantic":
        if dense is None or not hasattr(dense, "embed_sync"):
            raise ValueError("semantic chunking needs a dense embedder with embed_sync")
        return SemanticChunker(
            dense.embed_sync, settings.chunk_size_tokens, settings.chunk_overlap_tokens, **sizes
        )
    return StructureAwareChunker(settings.chunk_size_tokens, settings.chunk_overlap_tokens, **sizes)


def build_parser(settings: Settings) -> Parser:
    if settings.chunk_strategy == "docling":
        import os

        from rag_adapters.docling_backend import DoclingParser

        return DoclingParser(
            ocr=settings.docling_ocr,
            artifacts_path=os.path.join(settings.model_cache_dir, "docling"),
        )
    from rag_adapters.parsing import DocumentParser

    return DocumentParser()


def build_blob(settings: Settings) -> Any:
    from rag_adapters.blob import S3BlobStore

    return S3BlobStore(
        endpoint=settings.s3_endpoint,
        public_endpoint=settings.s3_public_endpoint,
        access_key=settings.s3_access_key,
        secret_key=settings.s3_secret_key,
        bucket=settings.s3_bucket,
        region=settings.s3_region,
        cors_origins=[o.strip() for o in settings.s3_cors_origins.split(",") if o.strip()],
    )
