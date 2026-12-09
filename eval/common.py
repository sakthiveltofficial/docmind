"""Builds an in-process index over eval/corpus with the SAME parser, chunker, contextual
headers, embedding models and reranker as production, so eval numbers mean something,
while needing no Docker. Vector search uses the in-memory store with identical ACL
pre-filter semantics as the Qdrant adapter."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag_adapters.factory import build_chunker, build_dense, build_reranker, build_sparse
from rag_adapters.parsing import DocumentParser, resolve_content_type
from rag_core.config import Settings
from rag_core.domain.models import AccessScope, IndexedPoint
from rag_core.services.authz import attachment_acl
from rag_core.services.ids import chunk_point_id
from rag_core.services.retrieval import RetrievalConfig, RetrievalService
from rag_core.testing import InMemoryVectorStore
from workers.stages.chunker import contextual_text

ROOT = Path(__file__).parent
CORPUS = ROOT / "corpus"
COLLECTION = "eval"
TENANT = "acme"
# The HR file lives only in the "hr" project; the handbook files are in both projects.
# A chat in the handbook project must never see the HR file (the leakage canary).
RESTRICTED = {"hr-compensation.md"}
CANARY = "CANARY-HR-7f3a"

SCOPES = {
    "tenant": AccessScope(TENANT, frozenset({"project:handbook"})),
    "hr": AccessScope(TENANT, frozenset({"project:hr"})),
}


@dataclass
class EvalIndex:
    settings: Settings
    retrieval: RetrievalService
    dense: Any
    store: InMemoryVectorStore
    reranker: Any


def load_golden(path: Path | None = None) -> list[dict[str, Any]]:
    path = path or ROOT / "golden_v1.jsonl"
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


async def build_index(settings: Settings | None = None) -> EvalIndex:
    settings = settings or Settings(llm_provider="fake")
    dense, sparse, reranker = (
        build_dense(settings),
        build_sparse(settings),
        build_reranker(settings),
    )
    chunker = build_chunker(settings, dense)
    parser = DocumentParser()
    store = InMemoryVectorStore()
    for path in sorted(CORPUS.iterdir()):
        ctype = resolve_content_type("", path.name)
        pages = parser.parse(path.read_bytes(), ctype or "text/plain", path.name)
        chunks = chunker.chunk(pages)
        embed_texts = [contextual_text(path.name, c.section, c.text) for c in chunks]
        dvecs = await dense.embed_documents(embed_texts)
        svecs = await sparse.embed_documents(embed_texts)
        acl = attachment_acl(owner_id="owner", project_id="hr")
        if path.name not in RESTRICTED:
            acl = sorted({*acl, "project:handbook"})
        await store.upsert(
            COLLECTION,
            [
                IndexedPoint(
                    point_id=chunk_point_id(path.name, 1, i),
                    dense=d,
                    sparse=s,
                    payload={
                        "tenant_id": TENANT,
                        "doc_id": path.name,
                        "filename": path.name,
                        "text": c.text,
                        "section": c.section,
                        "page": c.page,
                        "acl": acl,
                        "version": 1,
                    },
                )
                for i, (c, d, s) in enumerate(zip(chunks, dvecs, svecs, strict=True))
            ],
        )
    retrieval = RetrievalService(
        dense=dense,
        sparse=sparse,
        store=store,
        reranker=reranker,
        config=RetrievalConfig(
            top_k_dense=settings.top_k_dense,
            top_k_sparse=settings.top_k_sparse,
            rrf_k=settings.rrf_k,
            rerank_candidates=settings.rerank_candidates,
            rerank_top_n=settings.rerank_top_n,
        ),
    )
    return EvalIndex(settings, retrieval, dense, store, reranker)


def write_json(path: str | None, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2)
    print(text)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text, encoding="utf-8")
