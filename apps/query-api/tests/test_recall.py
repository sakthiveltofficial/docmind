"""Conversation recall: compacted turns stay searchable, scoped to their own chat."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
from query_api.memory import ShortTermMemory, _recall_turns, recall_for
from rag_core.config import Settings
from rag_core.domain.models import Principal
from rag_core.testing import HashDenseEmbedder

pytestmark = pytest.mark.unit


@dataclass
class Msg:
    role: str
    content: str


class MemoryRecall:
    """ConversationRecall's interface over a list, with cosine similarity."""

    def __init__(self) -> None:
        self.points: list[dict[str, Any]] = []

    async def count(self, *, tenant_id: str, user_id: str, conversation_id: str) -> int:
        return sum(1 for p in self.points if p["conversation_id"] == conversation_id)

    async def index(self, vectors, turns, *, tenant_id, user_id, conversation_id) -> None:
        for v, t in zip(vectors, turns, strict=True):
            self.points.append(
                {**t, "vector": v, "conversation_id": conversation_id, "user_id": user_id}
            )

    async def search(
        self, vector, *, tenant_id, user_id, conversation_id, before, limit, threshold
    ) -> list[dict[str, Any]]:
        def cos(a: list[float], b: list[float]) -> float:
            dot = sum(x * y for x, y in zip(a, b, strict=True))
            na = sum(x * x for x in a) ** 0.5
            nb = sum(y * y for y in b) ** 0.5
            return dot / (na * nb or 1)

        hits = [
            {**p, "score": cos(vector, p["vector"])}
            for p in self.points
            if p["conversation_id"] == conversation_id
            and p["user_id"] == user_id
            and p["position"] < before
        ]
        hits = sorted((h for h in hits if h["score"] >= threshold), key=lambda h: -h["score"])
        return sorted(hits[:limit], key=lambda h: h["position"])


CHAT = [
    Msg("user", "Give me three names for the coffee shop"),
    Msg("assistant", "1. Bean There 2. Brew Haven 3. Daily Grind"),
    Msg("user", "What is the capital of France?"),
    Msg("assistant", "Paris."),
    Msg("user", "Now plan the opening week"),
    Msg("assistant", "Monday soft launch, Saturday party."),
]
ME = Principal(user_id="u1", tenant_id="acme")


def _deps(recall: MemoryRecall) -> Any:
    settings = Settings(recall_min_score=0.2, recall_top_k=1)
    return SimpleNamespace(settings=settings, recall=recall, dense=HashDenseEmbedder())


def test_each_user_turn_is_paired_with_its_answer():
    turns = _recall_turns(CHAT, 0, 4)  # type: ignore[arg-type]
    assert [t["position"] for t in turns] == [0, 2]
    assert turns[0]["text"].startswith("User: Give me three names")
    assert "Brew Haven" in turns[0]["text"]


async def test_recall_indexes_lazily_and_returns_the_relevant_compacted_turn():
    recall = MemoryRecall()
    deps = _deps(recall)
    got = await recall_for(
        deps, ME, "c1", CHAT, compacted_count=4, question="what names did you give the coffee shop"
    )
    assert len(recall.points) == 2  # the compacted part was indexed on first use
    assert len(got) == 1 and "Brew Haven" in got[0]


async def test_recall_never_crosses_conversations_or_reads_uncompacted_turns():
    recall = MemoryRecall()
    deps = _deps(recall)
    await recall_for(deps, ME, "c1", CHAT, compacted_count=4, question="coffee shop names")
    assert await recall_for(deps, ME, "c2", [], compacted_count=0, question="coffee shop") == []
    # position 4 ("opening week") is still verbatim history, never recalled
    got = await recall_for(deps, ME, "c1", CHAT, compacted_count=4, question="opening week plan")
    assert all("opening week" not in g for g in got)


def test_summary_with_recall_appends_the_excerpts():
    mem = ShortTermMemory(
        summary="We named a coffee shop.",
        history=[],
        usage=None,  # type: ignore[arg-type]
        recalled=["User: names?\nAssistant: Brew Haven"],
    )
    text = mem.summary_with_recall()
    assert text.startswith("We named a coffee shop.") and "Brew Haven" in text
