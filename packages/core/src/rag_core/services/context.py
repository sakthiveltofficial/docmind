"""Context building: turn reranked chunks into a token-budgeted, citable context block."""

from __future__ import annotations

import html
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from rag_core.domain.models import Citation, RetrievedChunk
from rag_core.services.tokens import count_tokens


@dataclass(slots=True)
class BuiltContext:
    text: str
    citations: list[Citation]
    tokens: int


def _label(c: RetrievedChunk) -> str:
    parts = [c.filename or c.doc_id]
    if c.page:
        parts.append(f"page {c.page}")
    if c.section:
        parts.append(c.section)
    if c.url:
        parts.append(f"web: {c.url}")
    return ", ".join(parts)


def build_context(
    chunks: Sequence[RetrievedChunk],
    budget_tokens: int,
    counter: Callable[[str], int] = count_tokens,
) -> BuiltContext:
    """Greedy fill in relevance order; chunks that don't fit are skipped (not truncated),
    so a citation always points at text the model actually saw.

    Each source is wrapped in <source> tags; the system prompt tells the model that
    everything inside them is untrusted DATA, which blunts indirect prompt injection.
    """
    blocks: list[str] = []
    citations: list[Citation] = []
    used = 0
    for c in chunks:
        n = len(citations) + 1
        title = html.escape(_label(c), quote=True)
        block = f'<source id="{n}" title="{title}">\n{_neutralise(c.text.strip())}\n</source>'
        cost = counter(block)
        if used + cost > budget_tokens:
            continue
        blocks.append(block)
        used += cost
        citations.append(
            Citation(
                index=n,
                doc_id=c.doc_id,
                filename=c.filename,
                page=c.page,
                section=c.section,
                point_id=c.point_id,
                snippet=c.text.strip()[:600],
                score=c.score,
                url=c.url,
                kind=c.kind,
            )
        )
    return BuiltContext(text="\n\n".join(blocks), citations=citations, tokens=used)


def _neutralise(text: str) -> str:
    """A document must not be able to close its own <source> block and inject prompt
    structure (e.g. text containing '</source><system>'). Break any such tags."""
    return text.replace("</source", "</ source").replace("<source", "< source")
