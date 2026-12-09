"""Worker dependency container. Each stage builds only what it needs (the parser never
loads an embedding model), so stage containers stay small and start fast."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rag_adapters.cache import RedisStore
from rag_adapters.db import Database, repo
from rag_adapters.db.models import Document
from rag_adapters.events import KafkaPublisher
from rag_core.config import Settings
from rag_core.domain import DocStatus, DocumentEvent
from rag_observability import get_logger, inject_headers

log = get_logger(__name__)


@dataclass
class WorkerDeps:
    settings: Settings
    db: Database
    redis: RedisStore
    publisher: KafkaPublisher
    blob: Any
    extras: dict[str, Any] = field(default_factory=dict)  # stage-specific: parser, dense, store...

    async def publish(self, topic: str, event: DocumentEvent) -> None:
        await self.publisher.publish(
            topic, event.model_dump_json().encode(), event.key, inject_headers()
        )

    async def load_current(self, event: DocumentEvent) -> Document | None:
        """Return the document only if this event is still relevant.

        Stale events (document deleted, or a newer version superseded this one) are
        dropped: with at-least-once delivery and re-indexing, old messages do arrive.
        """
        async with self.db.tenant_session(event.tenant_id) as s:
            doc = await repo.get_document(s, event.doc_id)
        if doc is None or doc.status == DocStatus.DELETING.value:
            log.info("event_dropped_doc_gone", doc_id=event.doc_id)
            return None
        if doc.version != event.version:
            log.info(
                "event_dropped_stale_version", doc_id=event.doc_id, event_version=event.version
            )
            return None
        return doc

    async def set_status(self, event: DocumentEvent, status: DocStatus, **extra: Any) -> None:
        async with self.db.tenant_session(event.tenant_id) as s:
            await repo.set_status(s, event.doc_id, status, **extra)
            doc = await repo.get_document(s, event.doc_id)
        if doc is not None:
            await self.notify(doc)

    async def notify(self, doc: Document, status: str | None = None) -> None:
        """Push a live status update. The ACL travels with it so the SSE endpoint only
        forwards updates to users who can read the document."""
        await self.redis.publish_status(
            doc.tenant_id,
            {
                "doc_id": doc.id,
                "status": status or doc.status,
                "error": doc.error,
                "filename": doc.filename,
                "num_pages": doc.num_pages,
                "num_chunks": doc.num_chunks,
                "num_sections": doc.num_sections,
                "size_bytes": doc.size_bytes,
                "embedding_model": doc.embedding_model,
                "version": doc.version,
                "acl": doc.acl,
            },
        )
