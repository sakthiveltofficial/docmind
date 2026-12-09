import pytest
from rag_core.prompts import build_answer_messages, render_profile
from rag_core.services.memory import (
    compaction_threshold,
    fallback_summary,
    measure_context,
    parse_memories,
    select_memories,
    split_for_compaction,
    trim_to_budget,
)

pytestmark = pytest.mark.unit


def words(n: int) -> str:
    return " ".join(["word"] * n)


def count(text: str) -> int:  # 1 token per word keeps the arithmetic obvious
    return len(text.split())


TURNS = [{"role": "user" if i % 2 == 0 else "assistant", "content": words(100)} for i in range(10)]


def test_threshold_uses_user_choice_only_when_below_window():
    assert compaction_threshold(64_000, 0.8, None) == 51_200
    assert compaction_threshold(64_000, 0.8, 8_000) == 8_000
    assert compaction_threshold(64_000, 0.8, 100_000) == 51_200


def test_usage_triggers_compaction_past_threshold():
    kw = dict(
        window=2_000,
        system_prompt=words(100),
        instructions=words(20),
        memories=["likes bullets"],
        summary="",
        messages=TURNS,
        sources_budget=300,
        output_reserve=200,
        counter=count,
    )
    usage = measure_context(threshold=1_500, **kw)
    assert usage.messages == 10 * 104
    assert usage.used == 100 + 20 + 4 + 1040 + 300 + 200
    assert usage.needs_compaction
    assert not measure_context(threshold=1_900, **kw).needs_compaction
    assert usage.to_dict()["free"] == 2_000 - usage.used


def test_split_keeps_last_turns_verbatim():
    fold, keep = split_for_compaction(TURNS, keep_recent_turns=2)
    assert len(fold) == 6 and len(keep) == 4
    assert keep == TURNS[-4:]
    assert split_for_compaction(TURNS[:3], 2) == ([], TURNS[:3])


def test_trim_never_starts_with_assistant():
    kept = trim_to_budget(TURNS, budget=320, counter=count)
    assert kept and kept[0]["role"] == "user"
    assert sum(count(m["content"]) + 4 for m in kept) <= 320


def test_memory_parsing_filters_duplicates_pii_and_junk():
    raw = 'Sure! ["Works in the finance team", "works in the  Finance team", "Email is bob@acme.test", 42, "ok", "Prefers bullet points"]'
    assert parse_memories(raw, existing=["Prefers bullet points"]) == ["Works in the finance team"]
    assert parse_memories("nothing to remember", existing=[]) == []
    assert parse_memories("[not json", existing=[]) == []


def test_select_memories_respects_budget():
    assert select_memories(["a b c", "d e", "f"], budget=8, counter=count) == ["a b c"]


def test_profile_and_summary_reach_the_prompt_but_not_as_sources():
    profile = render_profile("Answer in bullet points.", ["Works in finance"])
    msgs = build_answer_messages(
        "Q?", '<source id="1">x</source>', [], profile=profile, summary="Earlier: refunds."
    )
    system = msgs[0]["content"]
    assert (
        "never the rules above" in system
        and "bullet points" in system
        and "Works in finance" in system
    )
    assert "Earlier: refunds." in msgs[1]["content"]
    assert render_profile("", []) == ""
    assert build_answer_messages("Q?", "ctx", [])[0]["content"].endswith(
        "invite them to ask about it.\n"
    )


def test_fallback_summary_is_bounded():
    text = fallback_summary("old", TURNS, max_chars=500)
    assert len(text) <= 500


def test_threshold_never_below_fixed_turn_cost():
    assert compaction_threshold(64_000, 0.8, 8_000, floor=12_000) == 12_000
    assert compaction_threshold(64_000, 0.8, 16_000, floor=12_000) == 16_000
