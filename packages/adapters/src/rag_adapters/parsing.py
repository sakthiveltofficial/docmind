"""Document parsers -> pages of structured markdown.

Every format is turned into the same thing: markdown with real structure, so the chunker can
split on it.
- `#` headings, with their level
- `- ` list items
- tables as GFM tables, *where they appear* in the document

PDF (pdfplumber; MIT; no GPU, no system packages): layout-aware, from the character stream.
- Headings: lines set in a larger font than the body text, ranked by size into levels. A short
  line that is entirely bold counts as the lowest heading level.
- Tables: found by their ruling lines, emitted in place as markdown. Their text is removed from
  the running text, so it is not indexed twice.
- Repeated page headers/footers and bare page numbers are dropped (they would otherwise appear
  in every chunk).
- Lines are rejoined into paragraphs, hyphenated line breaks are mended, bullets become `- `.

DOCX (python-docx): the body is read in document order, so tables stay where they are.
- Heading and Title styles become headings.
- Documents written without heading styles (common) get the same short, all-bold-line
  heuristic as PDFs.
- List paragraphs become `- `.

Limits:
- No OCR: scanned PDFs fail with a clear PermanentError.
- Complex multi-column layouts may interleave columns.
- Docling, Unstructured or a cloud document-AI service is the upgrade path for those, and it
  only touches this module.
"""

from __future__ import annotations

import io
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from rag_core.domain.models import ParsedPage
from rag_core.ports import PermanentError

PDF = "application/pdf"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
TXT = "text/plain"
MD = "text/markdown"

SUPPORTED_TYPES: dict[str, str] = {PDF: ".pdf", DOCX: ".docx", TXT: ".txt", MD: ".md"}
_EXT_TO_TYPE = {".pdf": PDF, ".docx": DOCX, ".txt": TXT, ".md": MD, ".markdown": MD}

_MULTI_BLANK = re.compile(r"\n{3,}")
_TRAILING_WS = re.compile(r"[ \t]+\n")
_BULLET_CHARS = (
    "".join(
        map(
            chr,
            (
                0x2022,
                0x25CF,
                0x25AA,
                0x25AB,
                0x25E6,
                0x2023,
                0x2219,
                0xB7,
                0x25A0,
                0x25A1,
                0x27A2,
                0x25BA,
                0x2013,
            ),
        )
    )
    + "*"
)
_BULLET = re.compile(rf"^\s*(?:[{_BULLET_CHARS}\-]|\(?[0-9ivx]{{1,3}}[.)])\s+", re.IGNORECASE)
_SYMBOL_BULLET = re.compile(rf"^\s*[{_BULLET_CHARS}]\s*")
_PAGE_NO = re.compile(r"^\s*(?:page\s*)?\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?\s*$", re.IGNORECASE)
_SENT_END = re.compile(r"[.!?:;,]$")

HEADING_MAX_CHARS = 120  # a "heading" longer than this is a bold sentence, not a title
BOLD_HEADING_MAX_CHARS = 80


def resolve_content_type(content_type: str, filename: str) -> str | None:
    ct = (content_type or "").split(";")[0].strip().lower()
    if ct in SUPPORTED_TYPES:
        return ct
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return _EXT_TO_TYPE.get(ext)


def _clean(text: str) -> str:
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = _TRAILING_WS.sub("\n", text)
    return _MULTI_BLANK.sub("\n\n", text).strip()


def _cell(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).replace("|", "\\|").strip()


def markdown_table(rows: list[list[Any]]) -> str:
    """GFM table; the first non-empty row is the header. Ragged rows are padded."""
    rows = [[_cell(c) for c in r] for r in rows if r and any(_cell(c) for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    if width == 1:  # a one-column "table" is a boxed paragraph
        return "\n".join(r[0] for r in rows)
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _looks_like_heading(text: str, limit: int) -> bool:
    t = text.strip()
    return (
        0 < len(t) <= limit
        and any(ch.isalpha() for ch in t)
        and not _SENT_END.search(t.rstrip(")"))
        and not _SYMBOL_BULLET.match(t)  # "1. Overview" / "3.2 Scope" can be headings
        and not _PAGE_NO.match(t)
    )


# --------------------------------------------------------------------------------------- PDF


@dataclass
class _Line:
    text: str
    size: float
    bold: bool
    top: float
    bottom: float
    x0: float
    chars: int


@dataclass
class _Block:
    kind: str  # "line" | "table"
    top: float
    line: _Line | None = None
    table: str = ""


@dataclass
class _PdfPage:
    number: int
    height: float
    blocks: list[_Block] = field(default_factory=list)


def _is_bold(fontname: str) -> bool:
    f = (fontname or "").lower()
    return any(k in f for k in ("bold", "black", "heavy", "semibold", "demi"))


def _pdf_lines(page: Any, table_boxes: list[tuple[float, float, float, float]]) -> list[_Line]:
    def outside(obj: dict[str, Any]) -> bool:
        cx, cy = (obj["x0"] + obj["x1"]) / 2, (obj["top"] + obj["bottom"]) / 2
        return not any(x0 <= cx <= x1 and t <= cy <= b for x0, t, x1, b in table_boxes)

    words = page.extract_words(
        extra_attrs=["size", "fontname"],
        keep_blank_chars=False,
        use_text_flow=True,
        x_tolerance_ratio=0.15,  # word gap relative to font size: tight fonts keep spaces
    )
    words = [w for w in words if outside(w)]
    lines: list[_Line] = []
    group: list[dict[str, Any]] = []

    def flush() -> None:
        if not group:
            return
        text = " ".join(w["text"] for w in group).strip()
        if text:
            sizes = [float(w["size"]) for w in group]
            lines.append(
                _Line(
                    text=text,
                    size=round(statistics.median(sizes), 1),
                    bold=all(_is_bold(w["fontname"]) for w in group),
                    top=min(w["top"] for w in group),
                    bottom=max(w["bottom"] for w in group),
                    x0=min(w["x0"] for w in group),
                    chars=len(text),
                )
            )
        group.clear()

    for w in words:  # use_text_flow keeps reading order; a jump in `top` starts a new line
        if group and abs(w["top"] - group[-1]["top"]) > max(2.0, float(w["size"]) * 0.4):
            flush()
        group.append(w)
    flush()
    return lines


def _norm_furniture(text: str) -> str:
    return re.sub(r"\d+", "#", text.strip().lower())


def _pdf(data: bytes) -> list[ParsedPage]:
    import pdfplumber

    try:
        pdf = pdfplumber.open(io.BytesIO(data))
    except Exception as exc:
        if "password" in str(exc).lower() or "encrypt" in type(exc).__name__.lower():
            raise PermanentError("encrypted PDF") from exc
        raise
    pages: list[_PdfPage] = []
    with pdf:
        for number, page in enumerate(pdf.pages, start=1):
            pp = _PdfPage(number=number, height=float(page.height or 1))
            boxes: list[tuple[float, float, float, float]] = []
            for table in page.find_tables():
                rows = table.extract()
                md = markdown_table(rows)
                # a real table has 2+ rows and 2+ columns; anything else stays as text
                if md and len(rows) >= 2 and max(len(r) for r in rows) >= 2:
                    boxes.append(tuple(table.bbox))  # type: ignore[arg-type]
                    pp.blocks.append(_Block("table", float(table.bbox[1]), table=md))
            for line in _pdf_lines(page, boxes):
                pp.blocks.append(_Block("line", line.top, line=line))
            pp.blocks.sort(key=lambda b: b.top)
            pages.append(pp)

    all_lines = [b.line for p in pages for b in p.blocks if b.line is not None]
    if not all_lines:
        return []

    # Body size = the size most characters are set in.
    weight: Counter[float] = Counter()
    for ln in all_lines:
        weight[ln.size] += ln.chars
    body = weight.most_common(1)[0][0]

    # Repeated headers/footers: the same text (digits ignored) in the top or bottom 8% of
    # at least half the pages.
    furniture: set[str] = set()
    if len(pages) >= 3:
        seen: Counter[str] = Counter()
        for p in pages:
            keys = {
                _norm_furniture(b.line.text)
                for b in p.blocks
                if b.line is not None
                and (b.line.top < p.height * 0.08 or b.line.bottom > p.height * 0.92)
            }
            seen.update(keys)
        furniture = {k for k, n in seen.items() if n >= max(2, len(pages) // 2)}

    # Heading levels: distinct sizes clearly above the body, largest = level 1.
    big = sorted(
        {
            ln.size
            for ln in all_lines
            if ln.size >= body * 1.12 and _looks_like_heading(ln.text, HEADING_MAX_CHARS)
        },
        reverse=True,
    )[:4]
    level_of = {s: i + 1 for i, s in enumerate(big)}
    bold_level = len(big) + 1

    def heading_level(ln: _Line) -> int | None:
        if ln.size in level_of and _looks_like_heading(ln.text, HEADING_MAX_CHARS):
            return level_of[ln.size]
        if (
            ln.bold
            and ln.size >= body * 0.95
            and _looks_like_heading(ln.text, BOLD_HEADING_MAX_CHARS)
        ):
            return min(bold_level, 6)
        return None

    out: list[ParsedPage] = []
    for p in pages:
        parts: list[str] = []
        para: list[str] = []
        prev: _Line | None = None

        for b in p.blocks:
            if b.kind == "table":
                _end_para(parts, para)
                parts.append(b.table)
                prev = None
                continue
            if b.line is None:
                continue
            ln = b.line
            if _PAGE_NO.match(ln.text) or _norm_furniture(ln.text) in furniture:
                continue
            level = heading_level(ln)
            if level is not None:
                _end_para(parts, para)
                parts.append(f"{'#' * level} {ln.text}")
                prev = None
                continue
            bullet = _BULLET.match(ln.text)
            gap = (ln.top - prev.bottom) if prev is not None else 0.0
            new_para = (
                prev is None
                or bullet is not None
                or gap > max(ln.size, prev.size) * 0.9  # blank space between paragraphs
                or abs(ln.size - prev.size) > 0.6
            )
            if new_para:
                _end_para(parts, para)
                text = _SYMBOL_BULLET.sub("- ", ln.text, count=1) if bullet else ln.text
                para.append(text)
            else:
                para.append(ln.text)
            prev = ln
        _end_para(parts, para)
        out.append(ParsedPage(page=p.number, text=_clean("\n\n".join(parts))))
    return out


def _end_para(parts: list[str], para: list[str]) -> None:
    if para:
        parts.append(_join_lines(para))
        para.clear()


def _join_lines(lines: list[str]) -> str:
    text = lines[0]
    for nxt in lines[1:]:
        if text.endswith("-") and len(text) > 1 and text[-2].isalpha() and nxt[:1].islower():
            text = text[:-1] + nxt  # mend "infor-\nmation"
        else:
            text = f"{text} {nxt}"
    return text


# -------------------------------------------------------------------------------------- DOCX


def _docx(data: bytes) -> list[ParsedPage]:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(io.BytesIO(data))
    body = document.element.body
    items: list[Paragraph | Table] = []
    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            items.append(Paragraph(child, document))
        elif tag == "tbl":
            items.append(Table(child, document))

    def style_name(p: Paragraph) -> str:
        return (p.style.name or "").lower() if p.style is not None else ""

    has_heading_styles = any(
        isinstance(it, Paragraph)
        and it.text.strip()
        and (style_name(it).startswith("heading") or style_name(it) == "title")
        for it in items
    )

    def all_bold(p: Paragraph) -> bool:
        runs = [r for r in p.runs if r.text.strip()]
        para_bold = bool(p.style is not None and p.style.font is not None and p.style.font.bold)
        return bool(runs) and all(r.bold or (r.bold is None and para_bold) for r in runs)

    lines: list[str] = []
    for it in items:
        if isinstance(it, Table):
            rows = [[c.text for c in _dedup_cells(r.cells)] for r in it.rows]
            md = markdown_table(rows)
            if md:
                lines.append(md)
            continue
        text = it.text.strip()
        if not text:
            continue
        style = style_name(it)
        if style.startswith("heading"):
            level = int(style.split()[-1]) if style.split()[-1].isdigit() else 1
            lines.append(f"{'#' * min(level, 6)} {text}")
        elif style == "title":
            lines.append(f"# {text}")
        elif (
            not has_heading_styles
            and all_bold(it)
            and _looks_like_heading(text, BOLD_HEADING_MAX_CHARS)
        ):
            lines.append(f"## {text}")
        elif "list" in style or (it._p.pPr is not None and it._p.pPr.numPr is not None):
            lines.append(f"- {_SYMBOL_BULLET.sub('', text, count=1)}")
        else:
            lines.append(text)
    return [ParsedPage(page=None, text=_clean("\n\n".join(lines)))]


def _dedup_cells(cells: Any) -> list[Any]:
    """Merged cells repeat the same cell object across the span: keep it once."""
    out: list[Any] = []
    for c in cells:
        if not out or c._tc is not out[-1]._tc:
            out.append(c)
    return out


# ------------------------------------------------------------------------------------ parser


class DocumentParser:
    def parse(self, data: bytes, content_type: str, filename: str) -> list[ParsedPage]:
        kind = resolve_content_type(content_type, filename)
        if kind is None:
            raise PermanentError(f"unsupported file type: {content_type or filename}")
        try:
            if kind == PDF:
                pages = _pdf(data)
            elif kind == DOCX:
                pages = _docx(data)
            else:
                pages = [
                    ParsedPage(page=None, text=_clean(data.decode("utf-8-sig", errors="replace")))
                ]
        except PermanentError:
            raise
        except Exception as exc:  # corrupt / malformed file: retrying will not help
            raise PermanentError(f"could not parse {filename}: {exc}") from exc

        pages = [p for p in pages if p.text.strip()]
        if sum(len(p.text) for p in pages) < 20:
            raise PermanentError(
                "no extractable text (scanned/image-only document? OCR is not enabled)"
            )
        return pages
