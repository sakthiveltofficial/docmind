import io

import pytest
from rag_adapters.chunking import StructureAwareChunker, split_sections
from rag_adapters.parsing import DOCX, DocumentParser, resolve_content_type
from rag_core.domain.models import ParsedPage
from rag_core.ports import PermanentError

pytestmark = pytest.mark.unit

MD = """# Refund Policy

Customers may request a refund within 30 days.

## Exceptions

Digital goods are non-refundable once downloaded.

### Enterprise

Enterprise contracts follow their own terms.
"""


def test_resolve_content_type_by_header_or_extension():
    assert resolve_content_type("application/pdf", "x.bin") == "application/pdf"
    assert resolve_content_type("application/octet-stream", "notes.md") == "text/markdown"
    assert resolve_content_type("", "image.png") is None


def test_split_sections_tracks_heading_path():
    sections = split_sections(MD)
    paths = [s for s, _ in sections]
    assert paths == [
        "Refund Policy",
        "Refund Policy > Exceptions",
        "Refund Policy > Exceptions > Enterprise",
    ]


def test_chunker_respects_sections_and_size():
    chunker = StructureAwareChunker(chunk_size=64, overlap=8, min_tokens=1)
    long_section = "# Big\n\n" + " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunker.chunk([ParsedPage(page=3, text=MD + "\n" + long_section)])
    assert all(c.page == 3 for c in chunks)
    assert any(c.section == "Refund Policy > Exceptions" for c in chunks)
    big = [c for c in chunks if c.section == "Big"]
    assert len(big) > 3
    assert max(c.token_count for c in big) <= 64


def test_chunker_rejects_bad_overlap():
    with pytest.raises(ValueError):
        StructureAwareChunker(chunk_size=10, overlap=10)


def test_parse_markdown_and_reject_empty():
    parser = DocumentParser()
    pages = parser.parse(MD.encode(), "text/markdown", "policy.md")
    assert pages[0].page is None and "30 days" in pages[0].text
    with pytest.raises(PermanentError):
        parser.parse(b"   ", "text/plain", "empty.txt")
    with pytest.raises(PermanentError):
        parser.parse(b"data", "image/png", "x.png")


def test_parse_docx_headings_become_markdown():
    import docx

    d = docx.Document()
    d.add_heading("Security Policy", level=1)
    d.add_paragraph("All laptops must use full disk encryption at all times.")
    buf = io.BytesIO()
    d.save(buf)
    pages = DocumentParser().parse(buf.getvalue(), DOCX, "sec.docx")
    assert pages[0].text.startswith("# Security Policy")
    assert "disk encryption" in pages[0].text


def test_corrupt_pdf_is_permanent_error():
    with pytest.raises(PermanentError):
        DocumentParser().parse(b"%PDF-1.4 garbage", "application/pdf", "bad.pdf")


# ------------------------------------------------------------------ structure-aware chunking


def words(n: int) -> int:  # the test counter: one token per word
    return n


def wc(text: str) -> int:
    return len(text.split())


def test_chunk_plus_header_always_fits_the_embedder():
    chunker = StructureAwareChunker(chunk_size=400, overlap=10, embed_max_tokens=100, counter=wc)
    text = "# A very long section title here\n\n" + " ".join(f"word{i}." for i in range(500))
    name = "a-file-with-a-long-name.pdf"
    for c in chunker.chunk([ParsedPage(page=1, text=text)], name):
        assert wc(f"{name} > {c.section}\n\n{c.text}") <= 100


def test_sections_carry_across_pages_and_cite_the_start_page():
    pages = [
        ParsedPage(page=1, text="# Terms\n\n" + "Alpha clause applies. " * 20),
        ParsedPage(page=2, text="Beta clause continues on the next page. " * 5),
    ]
    chunks = StructureAwareChunker(chunk_size=400, overlap=0, counter=wc).chunk(pages)
    assert len(chunks) == 1 and chunks[0].section == "Terms" and chunks[0].page == 1
    assert "Beta clause" in chunks[0].text


def test_tiny_sections_merge_into_the_next_keeping_their_heading():
    text = "# Doc\n\n## Prepared by\n\nAcme Ltd\n\n## Scope\n\n" + "The scope covers it. " * 30
    chunks = StructureAwareChunker(chunk_size=400, overlap=0, min_tokens=20, counter=wc).chunk(
        [ParsedPage(page=None, text=text)]
    )
    assert len(chunks) == 1
    assert chunks[0].section == "Doc"  # the common parent of both sections
    assert "## Prepared by" in chunks[0].text and "Acme Ltd" in chunks[0].text


def test_long_tables_split_by_rows_and_repeat_the_header():
    rows = "\n".join(f"| item {i} | {i * 10} |" for i in range(60))
    table = "| Item | Price |\n| --- | --- |\n" + rows
    chunks = StructureAwareChunker(chunk_size=60, overlap=5, min_tokens=1, counter=wc).chunk(
        [ParsedPage(page=1, text="# Prices\n\n" + table)]
    )
    assert len(chunks) > 1
    assert all(c.text.startswith("| Item | Price |\n| --- | --- |") for c in chunks)
    joined = "\n".join(c.text for c in chunks)
    assert all(f"| item {i} |" in joined for i in range(60))


def test_overlap_repeats_the_last_sentence_within_a_section_only():
    body = " ".join(f"Sentence {i} ends here." for i in range(40))
    chunks = StructureAwareChunker(chunk_size=40, overlap=6, min_tokens=1, counter=wc).chunk(
        [ParsedPage(page=1, text="# S\n\n" + body + "\n\n# T\n\nOther section text here.")]
    )
    s = [c for c in chunks if c.section == "S"]
    last_of_first = s[0].text.split(". ")[-1].rstrip(".")
    assert s[1].text.startswith(last_of_first)
    t = [c for c in chunks if c.section == "T"]
    assert t[0].text == "Other section text here."


# ------------------------------------------------------------------------------ DOCX / PDF


def test_docx_tables_stay_in_place_and_bold_lines_become_headings():
    import docx

    d = docx.Document()
    p = d.add_paragraph()
    p.add_run("Pricing").bold = True  # no heading styles anywhere: bold line = heading
    d.add_paragraph("The prices are below.")
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "Plan", "Price"
    t.cell(1, 0).text, t.cell(1, 1).text = "Basic", "10"
    d.add_paragraph("Taxes are extra.")
    buf = io.BytesIO()
    d.save(buf)
    text = DocumentParser().parse(buf.getvalue(), DOCX, "p.docx")[0].text
    assert text.startswith("## Pricing")
    assert text.index("| Plan | Price |") < text.index("Taxes are extra.")  # in place
    assert "| Basic | 10 |" in text


def _pdf(ops: list[str]) -> bytes:
    """A one-page PDF built by hand (Helvetica / Helvetica-Bold, ruling lines)."""
    content = "\n".join(ops).encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objs) + 1, xref)
    return out


def _text(x: int, y: int, size: int, s: str, font: str = "F1") -> str:
    return f"BT /{font} {size} Tf {x} {y} Td ({s}) Tj ET"


def test_pdf_font_sizes_become_headings_and_ruled_tables_become_markdown():
    ops = [
        _text(72, 740, 22, "Travel Policy", "F2"),
        _text(72, 700, 11, "Employees must book travel through the portal at least two weeks"),
        _text(72, 686, 11, "ahead of the trip, and keep every receipt for the expense claim."),
        _text(72, 650, 16, "Hotel limits", "F2"),
    ]
    # a 2x2 ruled table: rows at y 560-600 and 600-640, columns at x 72-272-472
    for y in (560, 600, 640):
        ops.append(f"72 {y} m 472 {y} l S")
    for x in (72, 272, 472):
        ops.append(f"{x} 560 m {x} 640 l S")
    ops += [
        _text(80, 615, 11, "City"),
        _text(280, 615, 11, "Limit"),
        _text(80, 575, 11, "London"),
        _text(280, 575, 11, "200 GBP"),
    ]
    text = DocumentParser().parse(_pdf(ops), "application/pdf", "t.pdf")[0].text
    assert text.startswith("# Travel Policy")
    assert "## Hotel limits" in text
    # the two body lines are one paragraph again
    assert "two weeks ahead of the trip" in text
    assert "| City | Limit |" in text and "| London | 200 GBP |" in text
    assert text.count("London") == 1  # table text is not repeated as running text
