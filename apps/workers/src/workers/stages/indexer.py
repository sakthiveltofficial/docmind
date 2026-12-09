"""Stage 4: write vectors + ACL payload to Qdrant. Also owns ACL changes and deletions,
because those are writes to the same index."""

from __future__ import annotations

from rag_adapters.db import repo
from rag_core.domain import DocStatus, DocumentEvent, EmbeddedChunk, IndexedPoint, Topics
from rag_core.ports import PermanentError, VectorStore
from rag_core.services.ids import collection_name
from rag_observability import get_logger

from workers.deps import WorkerDeps

log = get_logger(__name__)


class IndexerStage:
    name = "indexer"
    topics = [Topics.CHUNKS_EMBEDDED, Topics.DOC_ACL_CHANGED, Topics.DOC_DELETED]

    def __init__(self, deps: WorkerDeps, store: VectorStore) -> None:
        self.deps = deps
        self.store = store

    async def handle(self, event: DocumentEvent) -> None:
        if event.type == Topics.CHUNKS_EMBEDDED:
            await self._index(event)
        elif event.type == Topics.DOC_ACL_CHANGED:
            await self._acl_changed(event)
        elif event.type == Topics.DOC_DELETED:
            await self._delete(event)
        else:
            raise PermanentError(f"indexer cannot handle {event.type}")

    async def _index(self, event: DocumentEvent) -> None:
        doc = await self.deps.load_current(event)
        if doc is None or event.artifact_key is None:
            return
        if not doc.acl:
            raise PermanentError("document has no ACL; refusing to index (fail closed)")

        embedded = [EmbeddedChunk(**c) for c in await self.deps.blob.get_json(event.artifact_key)]
        if not embedded:
            raise PermanentError("nothing to index")
        dim = len(embedded[0].dense)
        model = doc.embedding_model or self.deps.settings.embedding_model
        collection = collection_name(model, dim)
        await self.store.ensure_collection(collection, dim)

        acl = list(doc.acl)
        points = [
            IndexedPoint(
                point_id=c.point_id,
                dense=c.dense,
                sparse=c.sparse,
                payload={
                    "tenant_id": c.tenant_id,
                    "doc_id": c.doc_id,
                    "version": c.version,
                    "chunk_index": c.index,
                    "text": c.text,
                    "page": c.page,
                    "section": c.section,
                    "filename": doc.filename,
                    "acl": acl,
                    "embedding_model": model,
                },
            )
            for c in embedded
        ]
        # Upsert is idempotent (deterministic point ids). Then remove points from older
        # versions of this document, and from the previous collection after a model change.
        await self.store.upsert(collection, points)
        await self.store.delete_document(
            collection, event.tenant_id, event.doc_id, keep_version=event.version
        )
        if doc.collection and doc.collection != collection:
            await self.store.delete_document(doc.collection, event.tenant_id, event.doc_id)

        async with self.deps.db.tenant_session(event.tenant_id) as s:
            await repo.set_status(
                s,
                event.doc_id,
                DocStatus.READY,
                num_chunks=len(points),
                collection=collection,
                embedding_model=model,
                error=None,
            )
            fresh = await repo.get_document(s, event.doc_id)
            await repo.bump_index_version(s, event.tenant_id)

        # Sharing may have changed while we were indexing (acl_changed events live on a
        # different topic, so ordering is not guaranteed): reconcile with the latest ACL.
        if fresh is not None and sorted(fresh.acl) != sorted(acl):
            await self.store.set_acl(collection, event.tenant_id, event.doc_id, list(fresh.acl))

        if fresh is not None:
            await self.deps.notify(fresh)
        await self.deps.publish(Topics.DOC_INDEXED, event.next(Topics.DOC_INDEXED))
        log.info("indexed", chunks=len(points), collection=collection)

    async def _acl_changed(self, event: DocumentEvent) -> None:
        async with self.deps.db.tenant_session(event.tenant_id) as s:
            doc = await repo.get_document(s, event.doc_id)
        if doc is None:
            return
        if doc.status == DocStatus.READY.value and doc.collection:
            # Metadata-only update: no re-chunking, no re-embedding.
            await self.store.set_acl(doc.collection, event.tenant_id, event.doc_id, list(doc.acl))
        # If the doc is still in the pipeline, _index() reads the latest ACL anyway.
        async with self.deps.db.tenant_session(event.tenant_id) as s:
            await repo.bump_index_version(s, event.tenant_id)
        await self.deps.notify(doc)
        log.info("acl_synced", acl_size=len(doc.acl))

    async def _delete(self, event: DocumentEvent) -> None:
        async with self.deps.db.tenant_session(event.tenant_id) as s:
            doc = await repo.get_document(s, event.doc_id)
        if doc is None:
            return
        # `collection` is only set once indexing succeeded; before that nothing is in the index.
        if doc.collection:
            await self.store.delete_document(doc.collection, event.tenant_id, event.doc_id)
        await self.deps.blob.delete_prefix(f"{event.tenant_id}/{event.doc_id}/")
        async with self.deps.db.tenant_session(event.tenant_id) as s:
            await repo.delete_document_row(s, event.doc_id)
            await repo.bump_index_version(s, event.tenant_id)
        await self.deps.notify(doc, status="deleted")
        log.info("document_deleted")
