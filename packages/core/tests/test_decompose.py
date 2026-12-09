import pytest
from rag_core.domain.models import RetrievedChunk
from rag_core.services.decompose import merge_ranked, parse_subqueries

pytestmark = pytest.mark.unit


def c(pid: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(point_id=pid, doc_id=pid[0], text=pid, score=score)


def test_parse_strips_bullets_dedups_and_drops_the_echo():
    raw = (
        '1. Hotel limits\n- "Meal limits"\n\n* hotel limits\nWhat are the limits?\nMFA for expenses'
    )
    assert parse_subqueries(raw, "What are the limits?", max_n=3) == [
        "Hotel limits",
        "Meal limits",
        "MFA for expenses",
    ]


def test_parse_returns_nothing_when_model_only_echoes():
    assert parse_subqueries("What are the limits?\n", "What are the limits?") == []


def test_merge_keeps_each_parts_best_passage_even_with_lower_scores():
    a = [c("a1", 0.9), c("a2", 0.8), c("a3", 0.7)]
    b = [c("b1", 0.2), c("b2", 0.1)]
    merged = merge_ranked([a, b], top_n=2)
    assert [x.point_id for x in merged] == ["a1", "b1"]  # round-robin coverage, then by score


def test_merge_dedups_by_point_keeping_higher_score():
    merged = merge_ranked([[c("x", 0.3)], [c("x", 0.6), c("y", 0.5)]], top_n=5)
    assert [(x.point_id, x.score) for x in merged] == [("x", 0.6), ("y", 0.5)]
