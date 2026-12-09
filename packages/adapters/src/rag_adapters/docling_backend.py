"""Docling backend (CHUNK_STRATEGY=docling): layout-model parsing + HybridChunker.

Why it exists next to the built-in parser/chunker:
- The built-in PDF parser reads the character stream (fonts, ruling lines). It is fast and
  light but cannot see layout: borderless tables, multi-column pages and figure captions
  come out as plain lines.
- Docling runs a layout model over each page (reading order, headings, lists, captions) and
  TableFormer for table structure, and returns a DoclingDocument: a typed tree of the whole
  document with the page of every item.
- Its HybridChunker walks that tree, so a chunk never straddles two sections, then splits
  and merges by tokens of *our* embedding model, so chunk + headings fit its input.

The two halves run in different workers (parser, chunker), so the DoclingDocument travels
in the parsed artifact in S3 (claim-check), next to the usual per-page markdown that the
UI and the fallback chunker use. Docling is an optional dependency group (it pulls in
PyTorch), so everything here imports it lazily.

Cost: a few seconds per PDF page on CPU and ~1 GB of RAM for the models, against
milliseconds for the built-in parser. That is the trade: use it where layout matters.
"""

from __future__ import annotations

import io
import os
import re
from collections.abc import Sequence
from typing import Any

from rag_core.domain.models import ChunkDraft, ParsedPage
from rag_core.ports import Chunker, Parser, PermanentError

from rag_adapters.chunking import _common_prefix, approx_counter, tokenizer_files
from rag_adapters.parsing import DOCX, MD, PDF, DocumentParser, resolve_content_type

# What Docling reads here; plain text has no structure to recover and goes to the fallback.
_EXTENSIONS = {PDF: ".pdf", DOCX: ".docx", MD: ".md"}


class DoclingParser:
    """`StructuredParser` backed by Docling. OCR is off by default (scanned PDFs still fail
    with a clear reason, as with the built-in parser): turning it on costs another model."""

    def __init__(
        self,
        *,
        ocr: bool = False,
        artifacts_path: str | None = None,
        fallback: Parser | None = None,
    ) -> None:
        self._ocr = ocr
        self._artifacts_path = artifacts_path
        self._fallback = fallback or DocumentParser()
        self._converter: Any = None

    def _get_converter(self) -> Any:
        if self._converter is None:  # loading the models takes seconds: once per worker
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption

            options = PdfPipelineOptions(do_ocr=self._ocr, do_table_structure=True)
            if self._artifacts_path and os.path.isdir(self._artifacts_path):
                options.artifacts_path = self._artifacts_path  # pre-downloaded models
            self._converter = DocumentConverter(
                allowed_formats=[InputFormat.PDF, InputFormat.DOCX, InputFormat.MD],
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)},
            )
        return self._converter

    def parse(self, data: bytes, content_type: str, filename: str) -> list[ParsedPage]:
        return self.parse_structured(data, content_type, filename)[0]

    def parse_structured(
        self, data: bytes, content_type: str, filename: str
    ) -> tuple[list[ParsedPage], dict[str, Any] | None]:
        kind = resolve_content_type(content_type, filename)
        if kind not in _EXTENSIONS:
            return self._fallback.parse(data, content_type, filename), None

        from docling.datamodel.base_models import ConversionStatus, DocumentStream

        # Docling detects the format from the name: make sure it has the right extension.
        name = filename if filename.lower().endswith(_EXTENSIONS[kind]) else "document"
        if name == "document":
            name += _EXTENSIONS[kind]
        try:
            result = self._get_converter().convert(
                DocumentStream(name=name, stream=io.BytesIO(data)), raises_on_error=False
            )
        except Exception as exc:  # corrupt / malformed file: retrying will not help
            raise PermanentError(f"could not parse {filename}: {exc}") from exc
        if result.status not in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
            errors = "; ".join(e.error_message for e in result.errors) or result.status.value
            raise PermanentError(f"could not parse {filename}: {errors}")

        document = result.document
        pages = document_pages(document)
        if sum(len(p.text) for p in pages) < 20:
            raise PermanentError(
                "no extractable text (scanned/image-only document? OCR is not enabled)"
            )
        return pages, document.export_to_dict()


def document_pages(document: Any) -> list[ParsedPage]:
    """Per-page markdown (for previews and the fallback chunker). Formats without pages
    (DOCX, Markdown) are one page with no number, as in the built-in parser."""
    if not document.pages:
        text = document.export_to_markdown(image_placeholder="").strip()
        return [ParsedPage(page=None, text=text)] if text else []
    pages = []
    for number in sorted(document.pages):
        text = document.export_to_markdown(page_no=number, image_placeholder="").strip()
        if text:
            pages.append(ParsedPage(page=number, text=text))
    return pages


class DoclingChunker:
    """`DocumentChunker` over Docling's HybridChunker.

    - Structure first: chunks follow the document tree, and their heading path becomes the
      section shown in citations (`Report > Results`).
    - Size second: tokens are counted with the embedding model's own tokenizer. The budget
      leaves room for the "filename > section" header added before embedding, so nothing
      is truncated by the embedder.
    - Tables are serialized as markdown tables, like the built-in parser's, so the answer
      writer and the citation preview see the same thing for both backends.
    - Undersized neighbours under the same headings are merged (`merge_peers`), and, as in
      the built-in chunker, a chunk still under `min_tokens` (a date line, a cover label)
      is folded into the next one with its heading kept in the text.
    """

    def __init__(
        self,
        chunk_size: int = 384,
        *,
        min_tokens: int = 64,
        embed_max_tokens: int = 512,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        cache_dir: str | None = None,
        fallback: Chunker,
    ) -> None:
        self.chunk_size = chunk_size
        self.min_tokens = min_tokens
        self.embed_max_tokens = embed_max_tokens
        self._model = embedding_model
        self._cache_dir = cache_dir
        self._fallback = fallback
        self._hf_tokenizer: Any = None

    def chunk(self, pages: Sequence[ParsedPage], filename: str | None = None) -> list[ChunkDraft]:
        """No document model (e.g. plain text, or parsed before Docling was enabled)."""
        return self._fallback.chunk(pages, filename)

    def chunk_document(
        self, document: dict[str, Any], filename: str | None = None
    ) -> list[ChunkDraft]:
        from docling_core.types.doc import DoclingDocument

        doc = DoclingDocument.model_validate(document)
        budget = self._budget(filename)
        tokenizer = self._tokenizer(budget)
        pieces = [
            _Piece(
                tuple(h for h in (chunk.meta.headings or []) if h.strip()),
                _tidy_tables(chunk.text.strip()),
                _first_page(chunk),
            )
            for chunk in _hybrid_chunker(tokenizer).chunk(dl_doc=doc)
            if chunk.text.strip()
        ]
        pieces = _fold_small(pieces, self.min_tokens, budget, tokenizer.count_tokens)
        return [
            ChunkDraft(
                text=p.text,
                page=p.page,
                section=" > ".join(p.path) or None,
                token_count=tokenizer.count_tokens(p.text),
            )
            for p in pieces
        ]

    def _budget(self, filename: str | None) -> int:
        """HybridChunker counts headings + text; reserve the filename part of our header."""
        reserve = approx_counter(f"{filename or ''} > \n\n") + 4
        return max(64, min(self.chunk_size, self.embed_max_tokens - reserve))

    def _tokenizer(self, max_tokens: int) -> Any:
        from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

        if self._hf_tokenizer is None:
            from transformers import PreTrainedTokenizerFast

            files = tokenizer_files(self._model, self._cache_dir)
            # The local tokenizer.json of the embedder (fastembed's cache) when we have it;
            # otherwise the Hugging Face hub copy of the same model.
            self._hf_tokenizer = (
                PreTrainedTokenizerFast(tokenizer_file=files[0])
                if files
                else HuggingFaceTokenizer.from_pretrained(model_name=self._model).tokenizer
            )
        return HuggingFaceTokenizer(tokenizer=self._hf_tokenizer, max_tokens=max_tokens)


class _Piece:
    __slots__ = ("headed", "page", "path", "text")

    def __init__(self, path: tuple[str, ...], text: str, page: int | None) -> None:
        self.path, self.text, self.page = path, text, page
        self.headed = False  # True once merged: the text then carries its own headings


def _fold_small(pieces: list[_Piece], min_tokens: int, budget: int, count: Any) -> list[_Piece]:
    """Fold a piece under `min_tokens` into the next one when both fit the budget. The
    small piece's heading goes into the text; the label becomes the common heading path."""
    out: list[_Piece] = []
    for piece in pieces:
        prev = out[-1] if out else None
        if prev is not None and count(prev.text) < min_tokens:
            common = _common_prefix([prev.path, piece.path])
            # A merged piece already carries its headings; never repeat one.
            head = (
                f"## {prev.path[-1]}\n"
                if prev.path and prev.path != piece.path and not prev.headed
                else ""
            )
            own = f"## {piece.path[-1]}\n" if piece.path and common != piece.path else ""
            text = f"{head}{prev.text}\n\n{own}{piece.text}"
            if count(text) <= budget:
                pages = [p for p in (prev.page, piece.page) if p]
                merged = _Piece(common or piece.path, text, min(pages) if pages else None)
                merged.headed = True
                out[-1] = merged
                continue
        out.append(piece)
    return out


_PADDING = re.compile(r" {2,}")
_RULE = re.compile(r"-{4,}")


def _tidy_tables(text: str) -> str:
    """Docling pads markdown table cells to equal width; the padding means nothing to the
    embedder (whitespace isn't a token) but bloats storage and citation previews."""
    return "\n".join(
        _RULE.sub("---", _PADDING.sub(" ", line)) if line.lstrip().startswith("|") else line
        for line in text.split("\n")
    )


def _hybrid_chunker(tokenizer: Any) -> Any:
    from docling_core.transforms.chunker.hierarchical_chunker import (
        ChunkingDocSerializer,
        ChunkingSerializerProvider,
    )
    from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
    from docling_core.transforms.serializer.markdown import MarkdownTableSerializer

    class MarkdownTables(ChunkingSerializerProvider):
        def get_serializer(self, doc: Any) -> Any:
            return ChunkingDocSerializer(doc=doc, table_serializer=MarkdownTableSerializer())

    return HybridChunker(
        tokenizer=tokenizer, merge_peers=True, serializer_provider=MarkdownTables()
    )


def _first_page(chunk: Any) -> int | None:
    pages = [
        prov.page_no
        for item in chunk.meta.doc_items
        for prov in (getattr(item, "prov", None) or [])
        if getattr(prov, "page_no", None)
    ]
    return min(pages) if pages else None
