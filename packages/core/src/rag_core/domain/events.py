"""Event contracts for the ingestion pipeline.

Claim-check pattern: events carry POINTERS (tenant, doc, version, artifact key),
never document content. Payloads live in object storage; the bus stays small.
"""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from pydantic import BaseModel, Field


class Topics:
    DOC_UPLOADED = "doc.uploaded"
    DOC_PARSED = "doc.parsed"
    CHUNKS_READY = "chunks.ready"
    CHUNKS_EMBEDDED = "chunks.embedded"
    DOC_INDEXED = "doc.indexed"
    DOC_ACL_CHANGED = "doc.acl_changed"
    DOC_DELETED = "doc.deleted"
    DLQ = "dlq"

    @classmethod
    def all(cls) -> list[str]:
        return [
            cls.DOC_UPLOADED,
            cls.DOC_PARSED,
            cls.CHUNKS_READY,
            cls.CHUNKS_EMBEDDED,
            cls.DOC_INDEXED,
            cls.DOC_ACL_CHANGED,
            cls.DOC_DELETED,
            cls.DLQ,
        ]


class DocumentEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid4()))
    type: str
    tenant_id: str
    doc_id: str
    version: int = 1
    artifact_key: str | None = None  # claim check: where the stage output lives
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    # Free-form extras (e.g. DLQ error info). Keep it small.
    meta: dict[str, str] = Field(default_factory=dict)

    @property
    def key(self) -> str:
        """Partition key: all events of one document are ordered, documents run in parallel."""
        return self.doc_id

    def next(self, type_: str, artifact_key: str | None = None) -> DocumentEvent:
        return DocumentEvent(
            type=type_,
            tenant_id=self.tenant_id,
            doc_id=self.doc_id,
            version=self.version,
            artifact_key=artifact_key,
        )
