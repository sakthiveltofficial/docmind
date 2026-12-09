import pytest
from rag_core.services.rrf import reciprocal_rank_fusion

pytestmark = pytest.mark.unit


def test_item_in_both_lists_beats_items_in_one():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "d", "a"]], k=60)
    ids = [i for i, _ in fused]
    # a: 1/61 + 1/63, c: 1/63 + 1/61 -> tie broken by first appearance (a first)
    assert ids[:2] == ["a", "c"]
    assert set(ids) == {"a", "b", "c", "d"}


def test_exact_scores():
    fused = dict(reciprocal_rank_fusion([["x", "y"], ["y"]], k=60))
    assert fused["x"] == pytest.approx(1 / 61)
    assert fused["y"] == pytest.approx(1 / 62 + 1 / 61)


def test_weights_shift_ranking():
    a_first = reciprocal_rank_fusion([["a"], ["b"]], weights=[2.0, 1.0])
    assert a_first[0][0] == "a"
    b_first = reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0, 2.0])
    assert b_first[0][0] == "b"


def test_duplicates_within_a_list_count_once():
    fused = dict(reciprocal_rank_fusion([["a", "a", "b"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 63)


def test_empty_inputs():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_invalid_args():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=0)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], weights=[1.0, 2.0])
