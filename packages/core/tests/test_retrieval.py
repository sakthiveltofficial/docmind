import pytest
from rag_core.domain.models import AccessScope, IndexedPoint
from rag_core.services.retrieval import RetrievalConfig, RetrievalService
from rag_core.testing import (
    HashDenseEmbedder,
    HashSparseEmbedder,
    InMemoryVectorStore,
    OverlapReranker,
)

pytestmark = pytest.mark.unit

COL = "test"
DOCS = [
    ("p1", "refunds", "Refunds are issued within 14 days of the request.", ["tenant:acme"]),
    ("p2", "security", "All laptops must use full disk encryption.", ["tenant:acme"]),
    ("p3", "salaries", "Salary bands for 2026: L4 earns 150k.", ["group:/acme/hr"]),
    ("p4", "other-tenant", "Refunds at Globex take 90 days.", ["tenant:globex"]),
]


async def _service():
    dense, sparse = HashDenseEmbedder(), HashSparseEmbedder()
    store = InMemoryVectorStore()
    texts = [d[2] for d in DOCS]
    dvecs = await dense.embed_documents(texts)
    svecs = await sparse.embed_documents(texts)
    await store.upsert(
        COL,
        [
            IndexedPoint(
                point_id=pid,
                dense=dv,
                sparse=sv,
                payload={
                    "tenant_id": "globex" if "globex" in acl[0] else "acme",
                    "doc_id": doc,
                    "text": text,
                    "acl": acl,
                    "version": 1,
                },
            )
            for (pid, doc, text, acl), dv, sv in zip(DOCS, dvecs, svecs, strict=True)
        ],
    )
    svc = RetrievalService(
        dense=dense,
        sparse=sparse,
        store=store,
        reranker=OverlapReranker(),
        config=RetrievalConfig(top_k_dense=10, top_k_sparse=10, rerank_top_n=3),
    )
    return svc


async def test_hybrid_rerank_finds_the_relevant_chunk_first():
    svc = await _service()
    scope = AccessScope("acme", frozenset({"tenant:acme", "user:bob"}))
    res = await svc.retrieve("how many days for refunds", scope, COL)
    assert res.reranked[0].point_id == "p1"
    assert res.fused and res.dense and res.sparse


async def test_acl_pre_filter_hides_restricted_and_cross_tenant_chunks():
    svc = await _service()
    scope = AccessScope("acme", frozenset({"tenant:acme", "user:carol"}))
    res = await svc.retrieve("salary bands refunds days", scope, COL, mode="hybrid")
    seen = {c.point_id for c in res.fused}
    assert "p3" not in seen  # HR-only
    assert "p4" not in seen  # other tenant


async def test_hr_member_sees_hr_chunk():
    svc = await _service()
    scope = AccessScope("acme", frozenset({"tenant:acme", "group:/acme/hr"}))
    res = await svc.retrieve("salary bands", scope, COL)
    assert res.reranked[0].point_id == "p3"


async def test_modes_return_stage_outputs():
    svc = await _service()
    scope = AccessScope("acme", frozenset({"tenant:acme"}))
    res = await svc.retrieve("disk encryption laptops", scope, COL, mode="hybrid")
    assert res.reranked == []  # rerank skipped in hybrid mode
    assert res.final("hybrid")[0].point_id == "p2"
