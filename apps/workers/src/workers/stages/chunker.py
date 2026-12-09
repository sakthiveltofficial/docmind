"""Stage 2: split pages into chunks with stable ids and contextual headers."""

from __future__ import annotations

import asyncio

from rag_core.domain import DocStatus, DocumentEvent, ParsedPage, StoredChunk, Topics
from rag_core.ports import Chunker, DocumentChunker, PermanentError
from rag_core.services.ids import artifact_key, chunk_point_id

from workers.deps import WorkerDeps


def contextual_text(filename: str, section: str | None, text: str) -> str:
    """Prepend document/section context before embedding ("contextual chunk headers").
    A chunk that says "the limit is 30 days" is far more retrievable when its embedding
    also knows it comes from 'refund-policy.pdf > Exceptions'."""
    header = filename if not section else f"{filename} > {section}"
    return f"{header}\n\n{text}"


class ChunkerStage:
    name = "chunker"
    topics = [Topics.DOC_PARSED]

    def __init__(self, deps: WorkerDeps, chunker: Chunker) -> None:
        self.deps = deps
        self.chunker = chunker

    async def handle(self, event: DocumentEvent) -> None:
        doc = await self.deps.load_current(event)
        if doc is None or event.artifact_key is None:
            return
        parsed = await self.deps.blob.get_json(event.artifact_key)
        pages = [ParsedPage(**p) for p in parsed["pages"]]

        document = parsed.get("document")  # a structured parser's tree, when there is one
        if document is not None and isinstance(self.chunker, DocumentChunker):
            drafts = await asyncio.to_thread(self.chunker.chunk_document, document, doc.filename)
        else:
            drafts = await asyncio.to_thread(self.chunker.chunk, pages, doc.filename)
        if not drafts:
            raise PermanentError("document produced no chunks")

        chunks = [
            StoredChunk(
                point_id=chunk_point_id(event.doc_id, event.version, i),
                doc_id=event.doc_id,
                tenant_id=event.tenant_id,
                version=event.version,
                index=i,
                text=d.text,
                embed_text=contextual_text(doc.filename, d.section, d.text),
                page=d.page,
                section=d.section,
                token_count=d.token_count,
            )
            for i, d in enumerate(drafts)
        ]
        key = artifact_key(event.tenant_id, event.doc_id, event.version, "chunks")
        await self.deps.blob.put_json(key, [c.model_dump() for c in chunks])
        sections = len({d.section for d in drafts if d.section})
        await self.deps.set_status(
            event, DocStatus.EMBEDDING, num_chunks=len(chunks), num_sections=sections
        )
        await self.deps.publish(Topics.CHUNKS_READY, event.next(Topics.CHUNKS_READY, key))
