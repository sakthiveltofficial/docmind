"""Ports: the interfaces the core depends on. Adapters implement them.

Swapping an embedding model, vector DB, reranker or LLM = a new adapter + config.
Tests use in-memory fakes of these protocols, so business logic is tested without Docker.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from rag_core.domain.models import (
    AccessScope,
    ChunkDraft,
    IndexedPoint,
    ParsedPage,
    RetrievedChunk,
    SparseVec,
)


class PermanentError(Exception):
    """A failure that retrying cannot fix (corrupt file, unsupported type). Goes straight to DLQ."""


@runtime_checkable
class DenseEmbedder(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def dim(self) -> int: ...

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


@runtime_checkable
class SparseEmbedder(Protocol):
    @property
    def model_id(self) -> str: ...

    async def embed_documents(self, texts: Sequence[str]) -> list[SparseVec]: ...

    async def embed_query(self, text: str) -> SparseVec: ...


@runtime_checkable
class Reranker(Protocol):
    @property
    def model_id(self) -> str: ...

    async def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        """Return one relevance score per text, same order as input."""
        ...


@dataclass(slots=True)
class LLMUsage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(slots=True)
class LLMDelta:
    text: str = ""
    usage: LLMUsage | None = None


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class ToolTurn:
    """One step of a tool-calling conversation: text and/or the tools the model chose."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: LLMUsage | None = None


class LLM(Protocol):
    @property
    def model_id(self) -> str: ...

    async def call_tools(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], max_tokens: int
    ) -> ToolTurn:
        """Native function calling (OpenAI tool schema). Messages may contain assistant
        `tool_calls` and `tool` results from earlier steps."""
        ...

    def stream(
        self, messages: list[dict[str, str]], max_tokens: int
    ) -> AsyncIterator[LLMDelta]: ...

    async def complete(self, messages: list[dict[str, str]], max_tokens: int) -> str: ...


class VectorStore(Protocol):
    async def ensure_collection(self, name: str, dim: int) -> None: ...

    async def upsert(self, name: str, points: Sequence[IndexedPoint]) -> None: ...

    async def search_dense(
        self, name: str, vector: list[float], scope: AccessScope, limit: int
    ) -> list[RetrievedChunk]: ...

    async def search_sparse(
        self, name: str, vector: SparseVec, scope: AccessScope, limit: int
    ) -> list[RetrievedChunk]: ...

    async def scroll(
        self, name: str, scope: AccessScope, limit: int, doc_id: str | None = None
    ) -> list[RetrievedChunk]:
        """Chunks visible to `scope` (optionally one document), in reading order. Same
        pre-filter as search: an agent reading whole files can never leave its scope."""
        ...

    async def set_acl(self, name: str, tenant_id: str, doc_id: str, acl: list[str]) -> None: ...

    async def delete_document(
        self, name: str, tenant_id: str, doc_id: str, keep_version: int | None = None
    ) -> None: ...


class BlobStore(Protocol):
    async def put_bytes(self, key: str, data: bytes, content_type: str) -> None: ...

    async def get_bytes(self, key: str) -> bytes: ...

    async def put_json(self, key: str, obj: Any) -> None: ...

    async def get_json(self, key: str) -> Any: ...

    async def head(self, key: str) -> int | None:
        """Size in bytes, or None if missing."""
        ...

    async def delete_prefix(self, prefix: str) -> None: ...

    def presign_put(self, key: str, content_type: str, expires: int = 900) -> str: ...

    def presign_get(self, key: str, filename: str, expires: int = 300) -> str: ...


class EventPublisher(Protocol):
    async def publish(
        self, topic: str, value: bytes, key: str, headers: dict[str, str]
    ) -> None: ...


class Parser(Protocol):
    def parse(self, data: bytes, content_type: str, filename: str) -> list[ParsedPage]: ...


class Chunker(Protocol):
    def chunk(
        self, pages: Sequence[ParsedPage], filename: str | None = None
    ) -> list[ChunkDraft]: ...


@runtime_checkable
class StructuredParser(Parser, Protocol):
    """A parser that also returns a structured document model (e.g. Docling's), which a
    `DocumentChunker` can use instead of the flat pages. None when the format has none."""

    def parse_structured(
        self, data: bytes, content_type: str, filename: str
    ) -> tuple[list[ParsedPage], dict[str, Any] | None]: ...


@runtime_checkable
class DocumentChunker(Chunker, Protocol):
    """A chunker that can chunk a `StructuredParser`'s document model; `chunk(pages)` stays
    the fallback for documents parsed without one."""

    def chunk_document(
        self, document: dict[str, Any], filename: str | None = None
    ) -> list[ChunkDraft]: ...


class PiiMasker(Protocol):
    def mask(self, text: str) -> str: ...
