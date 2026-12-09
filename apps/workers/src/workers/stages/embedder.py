"""Stage 3: batched dense + sparse embedding (with the content-hash embedding cache)."""

from __future__ import annotations

from rag_core.domain import DocStatus, DocumentEvent, EmbeddedChunk, StoredChunk, Topics
from rag_core.ports import DenseEmbedder, SparseEmbedder
from rag_core.services.ids import artifact_key
from rag_observability import get_logger

from workers.deps import WorkerDeps

log = get_logger(__name__)


class EmbedderStage:
    name = "embedder"
    topics = [Topics.CHUNKS_READY]

    def __init__(
        self, deps: WorkerDeps, dense: DenseEmbedder, sparse: SparseEmbedder, batch_size: int
    ) -> None:
        self.deps = deps
        self.dense = dense
        self.sparse = sparse
        self.batch_size = batch_size

    async def handle(self, event: DocumentEvent) -> None:
        doc = await self.deps.load_current(event)
        if doc is None or event.artifact_key is None:
            return
        chunks = [StoredChunk(**c) for c in await self.deps.blob.get_json(event.artifact_key)]

        embedded: list[EmbeddedChunk] = []
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i : i + self.batch_size]
            texts = [c.embed_text for c in batch]
            dense = await self.dense.embed_documents(texts)
            sparse = await self.sparse.embed_documents(texts)
            embedded.extend(
                EmbeddedChunk(**c.model_dump(), dense=d, sparse=s)
                for c, d, s in zip(batch, dense, sparse, strict=True)
            )

        log.info(
            "embedded",
            chunks=len(embedded),
            cache_hits=getattr(self.dense, "hits", None),
            cache_misses=getattr(self.dense, "misses", None),
        )
        key = artifact_key(event.tenant_id, event.doc_id, event.version, "embedded")
        await self.deps.blob.put_json(key, [e.model_dump() for e in embedded])
        await self.deps.set_status(event, DocStatus.INDEXING, embedding_model=self.dense.model_id)
        await self.deps.publish(Topics.CHUNKS_EMBEDDED, event.next(Topics.CHUNKS_EMBEDDED, key))
