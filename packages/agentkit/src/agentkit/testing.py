"""Test helpers: an in-memory retrieval stack over a tiny corpus, and an HTTP transport that
routes requests to in-process ASGI apps by host (several 'services' in one test process)."""

from __future__ import annotations

from collections.abc import Iterable

import httpx
from rag_core.domain.models import IndexedPoint
from rag_core.services.retrieval import RetrievalConfig, RetrievalService
from rag_core.testing import (
    HashDenseEmbedder,
    HashSparseEmbedder,
    InMemoryVectorStore,
    OverlapReranker,
)

COLLECTION = "chunks"

# (point_id, doc_id, text, acl)
CORPUS = [
    (
        "p1",
        "refund",
        "Refunds are issued within 14 days of the request. Store credit never expires.",
        ["tenant:acme"],
    ),
    (
        "p2",
        "security",
        "All laptops must use full disk encryption and a password manager.",
        ["tenant:acme"],
    ),
    ("p3", "salaries", "Salary band L4 pays 150k. CANARY-HR-7f3a.", ["group:/acme/hr"]),
]


async def memory_retrieval(
    corpus: Iterable[tuple[str, str, str, list[str]]] = CORPUS,
) -> RetrievalService:
    rows = list(corpus)
    dense, sparse, store = HashDenseEmbedder(), HashSparseEmbedder(), InMemoryVectorStore()
    texts = [r[2] for r in rows]
    dv, sv = await dense.embed_documents(texts), await sparse.embed_documents(texts)
    await store.upsert(
        COLLECTION,
        [
            IndexedPoint(
                point_id=pid,
                dense=d,
                sparse=s,
                payload={
                    "tenant_id": "acme",
                    "doc_id": doc,
                    "text": text,
                    "acl": acl,
                    "version": 1,
                    "filename": f"{doc}.md",
                },
            )
            for (pid, doc, text, acl), d, s in zip(rows, dv, sv, strict=True)
        ],
    )
    return RetrievalService(
        dense=dense,
        sparse=sparse,
        store=store,
        reranker=OverlapReranker(),
        config=RetrievalConfig(),
    )


class RoutingTransport(httpx.AsyncBaseTransport):
    """Sends each request to the ASGI app registered for its host."""

    def __init__(self, apps: dict[str, object]) -> None:
        self._transports = {host: httpx.ASGITransport(app=app) for host, app in apps.items()}  # type: ignore[arg-type]

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        transport = self._transports.get(request.url.host)
        if transport is None:
            raise httpx.ConnectError(f"no app for {request.url.host}", request=request)
        return await transport.handle_async_request(request)
