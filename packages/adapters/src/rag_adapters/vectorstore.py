"""Qdrant implementation of the VectorStore port (+ the semantic answer cache).

Production choices encoded here:
  * named vectors: "dense" (HNSW, cosine) + "sparse" (BM25 with server-side IDF)
  * int8 scalar quantization kept in RAM, full vectors on disk, rescoring on search
  * `tenant_id` payload index with is_tenant=True: Qdrant co-locates each tenant's data
    and builds per-tenant HNSW links, so filtered search stays fast at millions of points
  * `acl` keyword index: the ACL filter runs INSIDE the HNSW traversal (pre-filtering)
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from typing import Any

from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse
from rag_core.domain.models import AccessScope, IndexedPoint, RetrievedChunk, SparseVec


def _scope_filter(scope: AccessScope) -> models.Filter:
    # AccessScope's constructor already guarantees a tenant and >= 1 principal (fail closed).
    return models.Filter(
        must=[
            models.FieldCondition(key="tenant_id", match=models.MatchValue(value=scope.tenant_id)),
            models.FieldCondition(key="acl", match=models.MatchAny(any=sorted(scope.principals))),
        ]
    )


def _doc_filter(tenant_id: str, doc_id: str) -> list[models.Condition]:
    return [
        models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
        models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
    ]


class QdrantVectorStore:
    def __init__(self, url: str, api_key: str | None = None, hnsw_ef: int = 128) -> None:
        self.client = AsyncQdrantClient(url=url, api_key=api_key, timeout=30)
        self._ef = hnsw_ef
        self._known: set[str] = set()

    async def close(self) -> None:
        await self.client.close()

    async def ensure_collection(self, name: str, dim: int) -> None:
        if name in self._known:
            return
        if not await self.client.collection_exists(name):
            try:
                await self.client.create_collection(
                    collection_name=name,
                    vectors_config={
                        "dense": models.VectorParams(
                            size=dim, distance=models.Distance.COSINE, on_disk=True
                        )
                    },
                    sparse_vectors_config={
                        "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
                    },
                    hnsw_config=models.HnswConfigDiff(m=16, ef_construct=128, payload_m=16),
                    quantization_config=models.ScalarQuantization(
                        scalar=models.ScalarQuantizationConfig(
                            type=models.ScalarType.INT8, quantile=0.99, always_ram=True
                        )
                    ),
                )
            except UnexpectedResponse as exc:  # another worker created it concurrently
                if exc.status_code != 409:
                    raise
        await self._ensure_indexes(name)
        self._known.add(name)

    async def _ensure_indexes(self, name: str) -> None:
        indexes: list[tuple[str, Any]] = [
            (
                "tenant_id",
                models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True),
            ),
            ("acl", models.PayloadSchemaType.KEYWORD),
            ("doc_id", models.PayloadSchemaType.KEYWORD),
            ("version", models.PayloadSchemaType.INTEGER),
        ]
        for field, schema in indexes:
            await self.client.create_payload_index(
                collection_name=name, field_name=field, field_schema=schema, wait=True
            )

    async def upsert(self, name: str, points: Sequence[IndexedPoint], batch: int = 128) -> None:
        for i in range(0, len(points), batch):
            await self.client.upsert(
                collection_name=name,
                wait=True,
                points=[
                    models.PointStruct(
                        id=p.point_id,
                        vector={
                            "dense": p.dense,
                            "sparse": models.SparseVector(
                                indices=p.sparse.indices, values=p.sparse.values
                            ),
                        },
                        payload=p.payload,
                    )
                    for p in points[i : i + batch]
                ],
            )

    @staticmethod
    def _to_chunk(p: models.ScoredPoint) -> RetrievedChunk:
        pl = p.payload or {}
        return RetrievedChunk(
            point_id=str(p.id),
            doc_id=pl.get("doc_id", ""),
            text=pl.get("text", ""),
            filename=pl.get("filename", ""),
            page=pl.get("page"),
            section=pl.get("section"),
            score=p.score,
            acl=pl.get("acl", []),
            chunk_index=pl.get("chunk_index"),
        )

    async def _query(self, name: str, query: Any, using: str, scope: AccessScope, limit: int):
        try:
            res = await self.client.query_points(
                collection_name=name,
                query=query,
                using=using,
                query_filter=_scope_filter(scope),
                limit=limit,
                with_payload=True,
                search_params=models.SearchParams(
                    hnsw_ef=self._ef,
                    quantization=models.QuantizationSearchParams(rescore=True, oversampling=2.0),
                ),
            )
        except UnexpectedResponse as exc:
            if exc.status_code == 404:  # nothing indexed yet for this model
                return []
            raise
        return [self._to_chunk(p) for p in res.points]

    async def search_dense(
        self, name: str, vector: list[float], scope: AccessScope, limit: int
    ) -> list[RetrievedChunk]:
        return await self._query(name, vector, "dense", scope, limit)

    async def search_sparse(
        self, name: str, vector: SparseVec, scope: AccessScope, limit: int
    ) -> list[RetrievedChunk]:
        if not vector.indices:
            return []
        q = models.SparseVector(indices=vector.indices, values=vector.values)
        return await self._query(name, q, "sparse", scope, limit)

    async def scroll(
        self, name: str, scope: AccessScope, limit: int, doc_id: str | None = None
    ) -> list[RetrievedChunk]:
        flt = _scope_filter(scope)
        if doc_id is not None:
            flt.must.append(  # type: ignore[union-attr]
                models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
            )
        out: list[RetrievedChunk] = []
        offset: Any = None
        try:
            while len(out) < limit:
                points, offset = await self.client.scroll(
                    collection_name=name,
                    scroll_filter=flt,
                    limit=min(256, limit - len(out)),
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                out.extend(
                    self._to_chunk(
                        models.ScoredPoint(id=pt.id, version=0, score=0.0, payload=pt.payload)
                    )
                    for pt in points
                )
                if offset is None:
                    break
        except UnexpectedResponse as exc:
            if exc.status_code == 404:
                return []
            raise
        return sorted(out, key=lambda c: (c.filename, c.doc_id, c.chunk_index or 0))

    async def set_acl(self, name: str, tenant_id: str, doc_id: str, acl: list[str]) -> None:
        """Metadata-only update: sharing changes never re-chunk or re-embed."""
        if not acl:
            raise ValueError("refusing to write an empty ACL (fail closed)")
        await self.client.set_payload(
            collection_name=name,
            payload={"acl": acl},
            points=models.Filter(must=_doc_filter(tenant_id, doc_id)),
            wait=True,
        )

    async def delete_document(
        self, name: str, tenant_id: str, doc_id: str, keep_version: int | None = None
    ) -> None:
        must_not: list[models.Condition] = []
        if keep_version is not None:
            must_not.append(
                models.FieldCondition(key="version", match=models.MatchValue(value=keep_version))
            )
        try:
            await self.client.delete(
                collection_name=name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(must=_doc_filter(tenant_id, doc_id), must_not=must_not)
                ),
                wait=True,
            )
        except UnexpectedResponse as exc:
            if exc.status_code != 404:
                raise


class SemanticAnswerCache:
    """Paraphrase-tolerant answer cache, scoped exactly like the exact-match cache:
    tenant + index_version + ACL fingerprint + model/prompt version must all match."""

    def __init__(self, store: QdrantVectorStore, embedding_model: str, dim: int) -> None:
        from rag_core.services.ids import collection_name

        self._c = store.client
        self._dim = dim
        self.name = collection_name(embedding_model, dim).replace("chunks__", "semcache__", 1)
        self._ready = False

    async def _ensure(self) -> None:
        if self._ready:
            return
        if not await self._c.collection_exists(self.name):
            try:
                await self._c.create_collection(
                    collection_name=self.name,
                    vectors_config=models.VectorParams(
                        size=self._dim, distance=models.Distance.COSINE
                    ),
                )
            except UnexpectedResponse as exc:
                if exc.status_code != 409:
                    raise
            for f in ("tenant_id", "acl_fp", "scope"):
                await self._c.create_payload_index(self.name, f, models.PayloadSchemaType.KEYWORD)
        self._ready = True

    def _filter(self, tenant_id: str, acl_fp: str, scope: str) -> models.Filter:
        return models.Filter(
            must=[
                models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
                models.FieldCondition(key="acl_fp", match=models.MatchValue(value=acl_fp)),
                models.FieldCondition(key="scope", match=models.MatchValue(value=scope)),
                models.FieldCondition(key="expires_at", range=models.Range(gt=time.time())),
            ]
        )

    async def lookup(
        self, vector: list[float], *, tenant_id: str, acl_fp: str, scope: str, threshold: float
    ) -> dict[str, Any] | None:
        await self._ensure()
        res = await self._c.query_points(
            collection_name=self.name,
            query=vector,
            query_filter=self._filter(tenant_id, acl_fp, scope),
            limit=1,
            score_threshold=threshold,
            with_payload=True,
        )
        return dict(res.points[0].payload or {}) if res.points else None

    async def store(
        self,
        vector: list[float],
        *,
        tenant_id: str,
        acl_fp: str,
        scope: str,
        ttl_seconds: int,
        value: dict[str, Any],
    ) -> None:
        await self._ensure()
        payload = {
            **value,
            "tenant_id": tenant_id,
            "acl_fp": acl_fp,
            "scope": scope,
            "expires_at": time.time() + ttl_seconds,
        }
        await self._c.upsert(
            collection_name=self.name,
            points=[models.PointStruct(id=str(uuid.uuid4()), vector=vector, payload=payload)],
        )


class ConversationRecall:
    """Long conversations, Claude-style: older turns are folded into a summary (compaction),
    and the folded turns are also indexed here so later questions can pull back the exact
    words the summary dropped ("what was the second option you gave me?").

    One point per compacted turn (user message + the answer), filtered by tenant, user and
    conversation, so recall never crosses chats or users."""

    def __init__(self, store: QdrantVectorStore, embedding_model: str, dim: int) -> None:
        from rag_core.services.ids import collection_name

        self._c = store.client
        self._dim = dim
        self.name = collection_name(embedding_model, dim).replace("chunks__", "recall__", 1)
        self._ready = False

    async def _ensure(self) -> None:
        if self._ready:
            return
        if not await self._c.collection_exists(self.name):
            try:
                await self._c.create_collection(
                    collection_name=self.name,
                    vectors_config=models.VectorParams(
                        size=self._dim, distance=models.Distance.COSINE
                    ),
                )
            except UnexpectedResponse as exc:
                if exc.status_code != 409:
                    raise
            for f in ("tenant_id", "user_id", "conversation_id"):
                await self._c.create_payload_index(self.name, f, models.PayloadSchemaType.KEYWORD)
            await self._c.create_payload_index(
                self.name, "position", models.PayloadSchemaType.INTEGER
            )
        self._ready = True

    @staticmethod
    def _filter(tenant_id: str, user_id: str, conversation_id: str) -> list[Any]:
        return [
            models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
            models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id)),
            models.FieldCondition(
                key="conversation_id", match=models.MatchValue(value=conversation_id)
            ),
        ]

    async def count(self, *, tenant_id: str, user_id: str, conversation_id: str) -> int:
        await self._ensure()
        res = await self._c.count(
            self.name,
            count_filter=models.Filter(must=self._filter(tenant_id, user_id, conversation_id)),
            exact=True,
        )
        return int(res.count)

    async def index(
        self,
        vectors: Sequence[list[float]],
        turns: Sequence[dict[str, Any]],
        *,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
    ) -> None:
        """`turns`: {"position": n, "text": ...}; re-indexing a position overwrites it."""
        if not turns:
            return
        await self._ensure()
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{conversation_id}:{t['position']}")),
                vector=v,
                payload={
                    "tenant_id": tenant_id,
                    "user_id": user_id,
                    "conversation_id": conversation_id,
                    "position": t["position"],
                    "text": t["text"],
                },
            )
            for v, t in zip(vectors, turns, strict=True)
        ]
        await self._c.upsert(collection_name=self.name, points=points)

    async def search(
        self,
        vector: list[float],
        *,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
        before: int,
        limit: int,
        threshold: float,
    ) -> list[dict[str, Any]]:
        """Most relevant compacted turns (position < `before`), oldest first."""
        await self._ensure()
        must = [
            *self._filter(tenant_id, user_id, conversation_id),
            models.FieldCondition(key="position", range=models.Range(lt=before)),
        ]
        res = await self._c.query_points(
            collection_name=self.name,
            query=vector,
            query_filter=models.Filter(must=must),
            limit=limit,
            score_threshold=threshold,
            with_payload=True,
        )
        hits = [dict(p.payload or {}) | {"score": p.score} for p in res.points]
        return sorted(hits, key=lambda h: h["position"])

    async def delete_conversation(self, *, tenant_id: str, conversation_id: str) -> None:
        await self._ensure()
        await self._c.delete(
            collection_name=self.name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="tenant_id", match=models.MatchValue(value=tenant_id)
                        ),
                        models.FieldCondition(
                            key="conversation_id", match=models.MatchValue(value=conversation_id)
                        ),
                    ]
                )
            ),
        )
