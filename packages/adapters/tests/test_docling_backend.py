"""Docling backend. The first tests need no Docling; the rest run only where the optional
`docling` dependency group is installed (`uv sync --all-packages --group docling`)."""

import io

import pytest
from rag_adapters.chunking import StructureAwareChunker
from rag_adapters.docling_backend import DoclingChunker, DoclingParser
from rag_adapters.parsing import DOCX
from rag_core.domain.models import ParsedPage
from rag_core.ports import DocumentChunker, StructuredParser

pytestmark = pytest.mark.unit


def chunker(**kw) -> DoclingChunker:
    return DoclingChunker(fallback=StructureAwareChunker(), **kw)


def test_backends_implement_the_structured_ports():
    assert isinstance(DoclingParser(), StructuredParser)
    assert isinstance(chunker(), DocumentChunker)


def test_plain_text_skips_docling_and_has_no_document():
    pages, document = DoclingParser().parse_structured(
        b"Refunds are accepted within 30 days of purchase.", "text/plain", "r.txt"
    )
    assert document is None
    assert "30 days" in pages[0].text


def test_pages_without_a_document_use_the_fallback_chunker():
    drafts = chunker().chunk([ParsedPage(page=2, text="# Refunds\n\nWithin 30 days.")], "r.md")
    assert drafts[0].section == "Refunds" and drafts[0].page == 2


def test_budget_leaves_room_for_the_filename_header():
    c = chunker(chunk_size=384, embed_max_tokens=512)
    assert c._budget("r.pdf") == 384  # short name: the target size fits
    assert c._budget("quarterly report " * 300 + ".pdf") == 64  # absurd name: the floor
    assert chunker(chunk_size=600, embed_max_tokens=512)._budget("r.pdf") < 512


# ------------------------------------------------------------------ with Docling installed


def _docx() -> bytes:
    import docx

    d = docx.Document()
    d.add_heading("Travel Policy", level=1)
    d.add_paragraph("Employees book travel through the portal two weeks ahead.")
    d.add_heading("Hotel limits", level=2)
    d.add_paragraph("Hotel costs are capped per night, depending on the city.")
    t = d.add_table(rows=3, cols=2)
    for r, (city, cap) in enumerate([("City", "Cap"), ("London", "250"), ("Pune", "90")]):
        t.cell(r, 0).text, t.cell(r, 1).text = city, cap
    d.add_heading("Approvals", level=2)
    d.add_paragraph("Trips over five days need director approval.")
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_docling_docx_sections_tables_and_sizes():
    pytest.importorskip("docling")
    pages, document = DoclingParser().parse_structured(_docx(), DOCX, "travel.docx")
    assert document is not None and pages[0].page is None
    assert "| London" in pages[0].text  # per-page markdown keeps the table

    drafts = chunker(chunk_size=384, min_tokens=0).chunk_document(document, "travel.docx")
    by_section = {d.section: d.text for d in drafts}
    hotel = next(t for s, t in by_section.items() if s and s.endswith("Hotel limits"))
    assert "| London" in hotel and "250" in hotel  # table as markdown, under its heading
    assert any(s and s.endswith("Approvals") for s in by_section)
    assert all(0 < d.token_count <= 384 for d in drafts)


def test_tiny_pieces_fold_into_the_next_with_their_heading():
    from rag_adapters.docling_backend import _fold_small, _Piece

    pieces = [
        _Piece(("Invoice", "Dates"), "Valid until 8 January.", 1),
        _Piece(("Invoice", "Items"), "word " * 80, 2),
    ]
    out = _fold_small(pieces, min_tokens=64, budget=384, count=lambda t: len(t.split()))
    assert len(out) == 1
    assert out[0].path == ("Invoice",) and out[0].page == 1

    # a third tiny piece after a merge: the merged headings are not repeated
    pieces = [
        _Piece(("A", "x"), "one", 1),
        _Piece(("A", "y"), "two", 1),
        _Piece(("A", "z"), "3", 1),
    ]
    text = _fold_small(pieces, min_tokens=64, budget=384, count=lambda t: len(t.split()))[0].text
    assert text == "## x\none\n\n## y\ntwo\n\n## z\n3"
    assert out[0].text.startswith("## Dates\nValid until") and "## Items\n" in out[0].text


def test_tiny_piece_stays_when_the_merge_would_not_fit():
    from rag_adapters.docling_backend import _fold_small, _Piece

    pieces = [_Piece(("A",), "short", 1), _Piece(("B",), "word " * 380, 1)]
    out = _fold_small(pieces, min_tokens=64, budget=384, count=lambda t: len(t.split()))
    assert [p.path for p in out] == [("A",), ("B",)]


def test_table_padding_is_removed_but_text_is_not():
    from rag_adapters.docling_backend import _tidy_tables

    text = "Prices  below.\n| Plan     | Price |\n|----------|-------|\n| Basic    | 10    |"
    assert _tidy_tables(text).split("\n") == [
        "Prices  below.",
        "| Plan | Price |",
        "|---|---|",
        "| Basic | 10 |",
    ]


def test_docling_tiny_sections_fold_without_repeating_headings():
    pytest.importorskip("docling")
    _, document = DoclingParser().parse_structured(_docx(), DOCX, "travel.docx")
    drafts = chunker(min_tokens=64).chunk_document(document, "travel.docx")
    assert len(drafts) == 1  # every section of this tiny file is under 64 tokens
    text = drafts[0].text
    for heading in ("Travel Policy", "Hotel limits", "Approvals"):
        assert text.count(heading) == 1, heading
    assert drafts[0].section == "Travel Policy"
