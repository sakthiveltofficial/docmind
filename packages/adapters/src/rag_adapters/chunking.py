"""Chunking strategies.

structure (default): structure-aware, size-bounded.
- The parser gives markdown with real structure: headings, lists, tables in place.
- Sections follow the heading tree, *across pages*: a section that runs from page 3 to page 4
  is one section, and each chunk cites the page it starts on.
- Inside a section, paragraphs and tables are packed into chunks of about `chunk_size`
  tokens. Two limits apply:
  - Tokens are counted with the **embedding model's own tokenizer**.
  - A chunk plus its contextual header ("file > section") always fits the embedder's input
    limit, so no text is silently cut off before embedding.
- Long paragraphs are split at sentence boundaries. Consecutive chunks of the same section
  overlap by a sentence or two, never across sections.
- Tables are kept whole when they fit. A longer table is split by rows, and every part
  repeats the header row, so each part still reads as a table.
- Tiny sections (a cover-page label, a one-line heading) are merged into the next section,
  with their heading kept in the text, instead of becoming near-empty chunks that match
  everything.

semantic (opt-in): LlamaIndex SemanticSplitterNodeParser cuts where the embedding
similarity between adjacent sentences drops.
- Better topical coherence, but it embeds every sentence during ingestion (several times the
  embedding cost), so it is not the default for a system meant to ingest at volume.
"""

from __future__ import annotations

import glob
import os
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import lru_cache

from rag_core.domain.models import ChunkDraft, ParsedPage
from rag_core.services.tokens import count_tokens

TokenCounter = Callable[[str], int]

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", re.MULTILINE)
_HEADING_LINE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_HAS_WORD = re.compile(r"[A-Za-z0-9]")
_SENTENCE = re.compile(r"(?<=[.!?;:])\s+(?=[\"'“(\[]?[A-Z0-9])|\n+")

# Room for "filename > section" plus the blank line, when the filename is not known.
DEFAULT_HEADER_TOKENS = 48


def split_sections(text: str) -> list[tuple[str | None, str]]:
    """Split markdown-ish text into (section_path, body) pairs."""
    sections: list[tuple[str | None, str]] = []
    stack: list[tuple[int, str]] = []
    pos = 0
    current: str | None = None
    for m in _HEADING.finditer(text):
        body = text[pos : m.start()]
        if body.strip():
            sections.append((current, body))
        level, title = len(m.group(1)), m.group(2).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        current = " > ".join(t for _, t in stack)
        pos = m.end()
    tail = text[pos:]
    if tail.strip():
        sections.append((current, tail))
    return sections


# ----------------------------------------------------------------------------- tokenizers


def approx_counter(text: str) -> int:
    """Conservative stand-in when the embedder's tokenizer is not available: cl100k plus
    a margin (WordPiece tokenizers such as BERT/BGE produce ~10-25% more tokens)."""
    return int(count_tokens(text) * 1.25) + 2


@lru_cache(maxsize=4)
def embedder_token_counter(model: str, cache_dir: str | None) -> TokenCounter:
    """Token counter of the embedding model itself, from the tokenizer.json in the local
    model cache (fastembed / Hugging Face layout). Falls back to `approx_counter`."""
    for path in tokenizer_files(model, cache_dir):
        try:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(path)
            tok.no_truncation()
            return lambda text: len(tok.encode(text).ids)
        except Exception:  # noqa: S112 - try the next candidate
            continue
    return approx_counter


def tokenizer_files(model: str, cache_dir: str | None) -> list[str]:
    """Candidate tokenizer.json files of `model` in the local model caches."""
    name = model.rsplit("/", 1)[-1].lower()
    found: list[str] = []
    for root in [d for d in (cache_dir, os.getenv("HF_HOME")) if d]:
        for path in glob.glob(os.path.join(root, "**", "tokenizer.json"), recursive=True):
            if name in path.lower().replace("\\", "/"):
                found.append(path)
    return found


# ----------------------------------------------------------------------------- structure


@dataclass
class _Block:
    page: int | None
    text: str
    table: bool = False


@dataclass
class _Section:
    path: tuple[str, ...]
    heading: str | None  # the markdown heading line, kept when the section is merged
    blocks: list[_Block] = field(default_factory=list)

    @property
    def label(self) -> str | None:
        return " > ".join(self.path) or None


def _is_table(paragraph: str) -> bool:
    lines = [ln for ln in paragraph.splitlines() if ln.strip()]
    return len(lines) >= 2 and all(ln.lstrip().startswith("|") for ln in lines)


def sections_of(pages: Sequence[ParsedPage]) -> list[_Section]:
    """Blocks grouped into sections by the heading tree, which carries across pages."""
    out: list[_Section] = []
    stack: list[tuple[int, str]] = []
    current = _Section((), None)
    for page in pages:
        for para in re.split(r"\n\s*\n", page.text):
            para = para.strip()
            if not para:
                continue
            m = _HEADING_LINE.match(para) if "\n" not in para else None
            if m:
                if current.blocks:
                    out.append(current)
                level, title = len(m.group(1)), m.group(2).strip()
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, title))
                current = _Section(tuple(t for _, t in stack), para)
                continue
            # a heading glued to its first paragraph (no blank line): split it off
            first, _, rest = para.partition("\n")
            hm = _HEADING_LINE.match(first)
            if hm and rest.strip():
                if current.blocks:
                    out.append(current)
                level, title = len(hm.group(1)), hm.group(2).strip()
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, title))
                current = _Section(tuple(t for _, t in stack), first)
                para = rest.strip()
            current.blocks.append(_Block(page.page, para, table=_is_table(para)))
    if current.blocks:
        out.append(current)
    return out


# ------------------------------------------------------------------------------- chunker


@dataclass
class _Unit:
    page: int | None
    text: str
    tokens: int
    table: bool = False


class StructureAwareChunker:
    def __init__(
        self,
        chunk_size: int = 384,
        overlap: int = 48,
        *,
        min_tokens: int = 64,
        embed_max_tokens: int = 512,
        counter: TokenCounter | None = None,
    ) -> None:
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_tokens = min_tokens
        self.embed_max_tokens = embed_max_tokens
        self.count: TokenCounter = counter or approx_counter

    # ---- public

    def chunk(self, pages: Sequence[ParsedPage], filename: str | None = None) -> list[ChunkDraft]:
        return list(self._iter(pages, filename))

    # ---- helpers

    def _budget(self, filename: str | None, label: str | None) -> int:
        """Largest chunk that still fits the embedder with its contextual header."""
        if filename is None:
            header = DEFAULT_HEADER_TOKENS + (self.count(label) if label else 0)
        else:
            header = self.count(f"{filename} > {label}\n\n" if label else f"{filename}\n\n")
        # special tokens ([CLS]/[SEP]) and rounding slack
        return max(32, min(self.chunk_size, self.embed_max_tokens - header - 4))

    def _sentences(self, text: str) -> list[str]:
        return [s.strip() for s in _SENTENCE.split(text) if s and s.strip()]

    def _hard_split(self, text: str, limit: int) -> Iterator[str]:
        """Last resort for a 'sentence' longer than the limit: cut on words."""
        words, cur = text.split(), list[str]()
        for w in words:
            if cur and self.count(" ".join([*cur, w])) > limit:
                yield " ".join(cur)
                cur = []
            cur.append(w)
        if cur:
            yield " ".join(cur)

    def _pieces(self, body: str, limit: int) -> list[str]:
        """Split a paragraph into pieces of at most `limit` tokens on sentence boundaries."""
        if self.count(body) <= limit:
            return [body]
        out: list[str] = []
        cur: list[str] = []
        for sent in self._sentences(body):
            parts = [sent] if self.count(sent) <= limit else list(self._hard_split(sent, limit))
            for part in parts:
                if cur and self.count(" ".join([*cur, part])) > limit:
                    out.append(" ".join(cur))
                    cur = []
                cur.append(part)
        if cur:
            out.append(" ".join(cur))
        return out

    def _table_pieces(self, table: str, limit: int) -> list[str]:
        if self.count(table) <= limit:
            return [table]
        lines = [ln for ln in table.splitlines() if ln.strip()]
        has_sep = len(lines) > 1 and set(lines[1].replace("|", "").strip()) <= set("-: ")
        head = lines[:2] if has_sep else lines[:1]
        rows = lines[len(head) :]
        out: list[str] = []
        cur: list[str] = []
        for row in rows:
            if self.count(row) > limit - self.count("\n".join(head)):  # one huge row
                if cur:
                    out.append("\n".join([*head, *cur]))
                    cur = []
                out.extend(self._pieces(row, limit))
                continue
            if cur and self.count("\n".join([*head, *cur, row])) > limit:
                out.append("\n".join([*head, *cur]))
                cur = []
            cur.append(row)
        if cur:
            out.append("\n".join([*head, *cur]))
        return out

    def _units(self, blocks: Sequence[_Block], limit: int) -> list[_Unit]:
        # Text pieces leave room for the overlap carried in from the previous chunk.
        room = limit - self.overlap if limit - self.overlap >= 32 else limit
        out: list[_Unit] = []
        for b in blocks:
            pieces = self._table_pieces(b.text, limit) if b.table else self._pieces(b.text, room)
            out += [_Unit(b.page, p, self.count(p), b.table) for p in pieces]
        return out

    def _tail(self, unit: _Unit) -> str:
        """The last sentence(s) of a text unit, up to `overlap` tokens."""
        if unit.table or self.overlap <= 0:
            return ""
        picked: list[str] = []
        for sent in reversed(self._sentences(unit.text)):
            if self.count(" ".join([sent, *picked])) > self.overlap:
                break
            picked.insert(0, sent)
        return " ".join(picked) if picked and len(picked) < len(self._sentences(unit.text)) else ""

    def _pack(self, units: Sequence[_Unit], limit: int) -> Iterator[tuple[int | None, str]]:
        cur: list[_Unit] = []

        def size(us: Sequence[_Unit]) -> int:
            return self.count("\n\n".join(u.text for u in us))

        for u in units:
            if cur and size([*cur, u]) > limit:
                yield cur[0].page, "\n\n".join(x.text for x in cur)
                tail = self._tail(cur[-1])
                cur = []
                if tail and size([_Unit(u.page, tail, 0), u]) <= limit:
                    cur.append(_Unit(u.page, tail, self.count(tail)))
            cur.append(u)
        if cur:
            yield cur[0].page, "\n\n".join(x.text for x in cur)

    def _merged(self, sections: list[_Section], filename: str | None) -> list[_Section]:
        """Fold tiny sections into the next one (their heading stays in the text)."""
        out: list[_Section] = []
        carry: list[_Section] = []

        def tokens(sec: _Section) -> int:
            return sum(self.count(b.text) for b in sec.blocks)

        def with_heading(sec: _Section) -> list[_Block]:
            first_page = sec.blocks[0].page if sec.blocks else None
            head = [_Block(first_page, sec.heading)] if sec.heading else []
            return head + sec.blocks

        for sec in sections:
            if carry:
                blocks = [b for c in carry for b in with_heading(c)]
                common = _common_prefix([c.path for c in carry] + [sec.path])
                path = common if common else sec.path
                heading_kept = with_heading(sec) if path != sec.path else sec.blocks
                sec = _Section(path, None, blocks + heading_kept)
                carry = []
            if tokens(sec) < self.min_tokens:
                carry.append(sec)
                continue
            out.append(sec)
        if carry:  # trailing small sections: join the previous section if it fits
            blocks = [b for c in carry for b in with_heading(c)]
            if out and tokens(out[-1]) + sum(self.count(b.text) for b in blocks) <= self._budget(
                filename, out[-1].label
            ):
                out[-1].blocks.extend(blocks)
            else:
                path = _common_prefix([c.path for c in carry]) or carry[0].path
                out.append(_Section(path, None, blocks))
        return out

    def _iter(self, pages: Sequence[ParsedPage], filename: str | None) -> Iterator[ChunkDraft]:
        for sec in self._merged(sections_of(pages), filename):
            limit = self._budget(filename, sec.label)
            for page, text in self._pack(self._units(sec.blocks, limit), limit):
                text = text.strip()
                if not _HAS_WORD.search(text):
                    continue
                yield ChunkDraft(
                    text=text, page=page, section=sec.label, token_count=self.count(text)
                )


def _common_prefix(paths: Sequence[tuple[str, ...]]) -> tuple[str, ...]:
    if not paths:
        return ()
    out: list[str] = []
    for parts in zip(*paths, strict=False):
        if len(set(parts)) != 1:
            break
        out.append(parts[0])
    return tuple(out)


class SemanticChunker(StructureAwareChunker):
    def __init__(
        self,
        embed_fn: Callable[[Sequence[str]], list[list[float]]],
        chunk_size: int = 384,
        overlap: int = 48,
        breakpoint_percentile: int = 95,
        **kwargs: object,
    ) -> None:
        super().__init__(chunk_size, overlap, **kwargs)  # type: ignore[arg-type]
        from llama_index.core.embeddings import BaseEmbedding
        from llama_index.core.node_parser import SemanticSplitterNodeParser
        from pydantic import PrivateAttr

        class _FnEmbedding(BaseEmbedding):  # adapts our embedder to LlamaIndex
            _fn: Callable[[Sequence[str]], list[list[float]]] = PrivateAttr()

            def __init__(self, fn: Callable[[Sequence[str]], list[list[float]]]) -> None:
                super().__init__(model_name="adapter")
                self._fn = fn

            def _get_query_embedding(self, query: str) -> list[float]:
                return self._fn([query])[0]

            def _get_text_embedding(self, text: str) -> list[float]:
                return self._fn([text])[0]

            def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
                return self._fn(texts)

            async def _aget_query_embedding(self, query: str) -> list[float]:
                return self._get_query_embedding(query)

        self._semantic = SemanticSplitterNodeParser(
            embed_model=_FnEmbedding(embed_fn),
            buffer_size=1,
            breakpoint_percentile_threshold=breakpoint_percentile,
        )

    def _pieces(self, body: str, limit: int) -> list[str]:
        from llama_index.core import Document

        out: list[str] = []
        for node in self._semantic.get_nodes_from_documents([Document(text=body)]):
            text = node.get_content()
            # Semantic groups can be long; cap them on sentence boundaries.
            out.extend(super()._pieces(text, limit) if self.count(text) > limit else [text])
        return out
