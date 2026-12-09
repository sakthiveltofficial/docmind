"""Stage 1: download the original file, dedupe by content hash, extract text per page."""

from __future__ import annotations

import asyncio
from typing import Any

from rag_adapters.db import repo
from rag_core.domain import DocStatus, DocumentEvent, Topics
from rag_core.ports import Parser, StructuredParser
from rag_core.services.ids import artifact_key, sha256_hex
from rag_observability import get_logger

from workers.deps import WorkerDeps

log = get_logger(__name__)


class ParserStage:
    name = "parser"
    topics = [Topics.DOC_UPLOADED]

    def __init__(self, deps: WorkerDeps, parser: Parser) -> None:
        self.deps = deps
        self.parser = parser

    async def handle(self, event: DocumentEvent) -> None:
        doc = await self.deps.load_current(event)
        if doc is None:
            return
        await self.deps.set_status(event, DocStatus.PARSING, error=None)

        data = await self.deps.blob.get_bytes(doc.blob_key)
        digest = sha256_hex(data)

        # Check-and-claim under a lock: two copies uploaded seconds apart are parsed at the
        # same time, and without the lock neither would see the other and both get indexed.
        async with self.deps.db.tenant_session(event.tenant_id) as s:
            place = {"conversation_id": doc.conversation_id, "project_id": doc.project_id}
            await repo.lock_content(s, sha256=digest, owner_id=doc.owner_id, **place)
            original = await repo.find_duplicate(
                s, sha256=digest, owner_id=doc.owner_id, exclude_id=doc.id, **place
            )
            if original is None:
                await repo.claim_content(s, doc.id, digest)
        duplicate_of = original.id if original else None
        if duplicate_of:
            # This exact file is already in the same chat/project: skip the cost.
            log.info("duplicate_document", duplicate_of=duplicate_of)
            await self.deps.set_status(
                event, DocStatus.DUPLICATE, sha256=digest, duplicate_of=duplicate_of
            )
            return

        document: dict[str, Any] | None = None
        if isinstance(self.parser, StructuredParser):  # e.g. Docling: keep its document tree
            pages, document = await asyncio.to_thread(
                self.parser.parse_structured, data, doc.content_type, doc.filename
            )
        else:
            pages = await asyncio.to_thread(self.parser.parse, data, doc.content_type, doc.filename)
        key = artifact_key(event.tenant_id, event.doc_id, event.version, "parsed")
        artifact: dict[str, Any] = {
            "filename": doc.filename,
            "pages": [p.model_dump() for p in pages],
        }
        if document is not None:
            artifact["document"] = document
        await self.deps.blob.put_json(key, artifact)
        await self.deps.set_status(event, DocStatus.CHUNKING, sha256=digest, num_pages=len(pages))
        await self.deps.publish(Topics.DOC_PARSED, event.next(Topics.DOC_PARSED, key))
