"""Query decomposition for multi-part questions (used only after a retrieval miss).

A cross-encoder scores (query, passage) pairs. "What are the hotel limits, and do I need MFA?"
matches no single passage well, so every score lands under the refusal threshold even though
each half is answerable. Splitting the question and reranking each part against its own
wording restores the signal; the merged list is then graded exactly like a normal retrieval.
"""

from __future__ import annotations

import re

from rag_core.domain.models import RetrievedChunk

_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


def parse_subqueries(raw: str, original: str, max_n: int = 3) -> list[str]:
    """LLM output -> distinct sub-queries. Empty when the model only echoed the question
    (nothing new to search for, so the caller should refuse as before)."""
    seen = {original.strip().lower()}
    out: list[str] = []
    for line in raw.splitlines():
        q = _BULLET.sub("", line).strip().strip('"').strip()
        if len(q) < 3 or len(q) > 500 or q.lower() in seen:
            continue
        seen.add(q.lower())
        out.append(q)
        if len(out) == max_n:
            break
    return out


def merge_ranked(ranked_lists: list[list[RetrievedChunk]], top_n: int) -> list[RetrievedChunk]:
    """Round-robin merge so every sub-question keeps its best passages, de-duplicated by point
    (keeping the higher score), then ordered by score and capped at top_n."""
    best: dict[str, RetrievedChunk] = {}
    order: list[str] = []
    depth = max((len(r) for r in ranked_lists), default=0)
    for i in range(depth):
        for ranked in ranked_lists:
            if i >= len(ranked):
                continue
            c = ranked[i]
            if c.point_id not in best:
                order.append(c.point_id)
                best[c.point_id] = c
            elif c.score > best[c.point_id].score:
                best[c.point_id] = c
    # Coverage first (round-robin picks), then score: take the first top_n picks, sort them.
    picked = [best[pid] for pid in order[:top_n]]
    return sorted(picked, key=lambda c: c.score, reverse=True)
