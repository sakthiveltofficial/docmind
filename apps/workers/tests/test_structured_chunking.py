"""The chunker stage uses a structured document (Docling's) when the parser stored one,
and the page-based chunker otherwise. No Docling needed: the backends are fakes."""

from types import SimpleNamespace
from typing import Any

import pytest
from rag_core.domain import DocumentEvent
from rag_core.domain.models import ChunkDraft
from rag_core.ports import DocumentChunker
from workers.stages.chunker import ChunkerStage

pytestmark = pytest.mark.unit

EVENT = DocumentEvent(type="doc.parsed", tenant_id="acme", doc_id="d1", artifact_key="parsed")


class FakeChunker:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def chunk(self, pages, filename=None):
        self.calls.append("pages")
        return [ChunkDraft(text=p.text, page=p.page) for p in pages]

    def chunk_document(self, document, filename=None):
        self.calls.append("document")
        return [ChunkDraft(text=t, section="Intro") for t in document["texts"]]


def deps_with(artifact: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    out: dict[str, Any] = {}

    async def get_json(key):
        return artifact

    async def put_json(key, value):
        out["chunks"] = value

    async def load_current(event):
        return SimpleNamespace(filename="r.pdf")

    async def set_status(event, status, **extra):
        out["status"] = extra

    async def publish(topic, event):
        out["published"] = topic

    blob = SimpleNamespace(get_json=get_json, put_json=put_json)
    deps = SimpleNamespace(
        blob=blob, load_current=load_current, set_status=set_status, publish=publish
    )
    return deps, out


async def test_structured_document_goes_to_chunk_document():
    chunker = FakeChunker()
    assert isinstance(chunker, DocumentChunker)
    deps, out = deps_with(
        {"pages": [{"page": 1, "text": "flat"}], "document": {"texts": ["a", "b"]}}
    )
    await ChunkerStage(deps, chunker).handle(EVENT)  # type: ignore[arg-type]
    assert chunker.calls == ["document"]
    assert [c["text"] for c in out["chunks"]] == ["a", "b"]
    assert out["chunks"][0]["embed_text"].startswith("r.pdf > Intro")
    assert out["status"]["num_sections"] == 1


async def test_without_a_document_the_pages_are_chunked():
    chunker = FakeChunker()
    deps, out = deps_with({"pages": [{"page": 1, "text": "flat"}]})
    await ChunkerStage(deps, chunker).handle(EVENT)  # type: ignore[arg-type]
    assert chunker.calls == ["pages"]
    assert out["chunks"][0]["page"] == 1
