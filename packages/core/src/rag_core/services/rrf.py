"""Reciprocal Rank Fusion (Cormack et al., 2009).

RRF merges ranked lists using only ranks, not raw scores. That matters for hybrid search:
cosine similarity and BM25 scores live on different scales and can't be added directly.

    score(d) = sum over lists of  weight / (k + rank(d))      rank starts at 1

k (default 60) dampens the advantage of the very top positions.
"""

from __future__ import annotations

from collections.abc import Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    if k <= 0:
        raise ValueError("k must be positive")
    if weights is not None and len(weights) != len(rankings):
        raise ValueError("weights must match rankings")

    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    order = 0
    for i, ranking in enumerate(rankings):
        w = 1.0 if weights is None else weights[i]
        seen_in_list: set[str] = set()
        for rank, item in enumerate(ranking, start=1):
            if item in seen_in_list:  # ignore duplicates inside one list
                continue
            seen_in_list.add(item)
            scores[item] = scores.get(item, 0.0) + w / (k + rank)
            if item not in first_seen:
                first_seen[item] = order
                order += 1

    # Deterministic: score desc, then first appearance.
    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))
