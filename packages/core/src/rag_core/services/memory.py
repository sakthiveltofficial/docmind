"""Short-term memory (context window + compaction) and long-term memory helpers.

Pure functions only: the query API does the I/O. The model of a turn's prompt is

    system rules + user profile (instructions, long-term memories)
  + rolling summary of compacted turns            <- short-term memory, compressed
  + recent turns verbatim                         <- short-term memory, exact
  + retrieved sources (budgeted) + question
  + reserved space for the answer

When that total crosses the auto-compact threshold, older turns are folded into the
summary by the LLM and only the last few turns stay verbatim, like Claude's /compact.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from rag_core.services.tokens import count_tokens

Counter = Callable[[str], int]


@dataclass(frozen=True)
class ContextUsage:
    window: int
    threshold: int
    system: int
    instructions: int
    memory: int
    summary: int
    messages: int
    sources_reserved: int
    output_reserved: int

    @property
    def used(self) -> int:
        return (
            self.system
            + self.instructions
            + self.memory
            + self.summary
            + self.messages
            + self.sources_reserved
            + self.output_reserved
        )

    @property
    def free(self) -> int:
        return max(0, self.window - self.used)

    @property
    def needs_compaction(self) -> bool:
        return self.used > self.threshold

    def to_dict(self) -> dict[str, int | float | bool]:
        return {
            "window": self.window,
            "threshold": self.threshold,
            "used": self.used,
            "free": self.free,
            "used_pct": round(100 * self.used / self.window, 1) if self.window else 0.0,
            "needs_compaction": self.needs_compaction,
            "system": self.system,
            "instructions": self.instructions,
            "memory": self.memory,
            "summary": self.summary,
            "messages": self.messages,
            "sources_reserved": self.sources_reserved,
            "output_reserved": self.output_reserved,
        }


def message_tokens(messages: Sequence[dict[str, str]], counter: Counter = count_tokens) -> int:
    # ~4 tokens of chat-format overhead per message.
    return sum(counter(m["content"]) + 4 for m in messages)


def compaction_threshold(window: int, ratio: float, user_choice: int | None, floor: int = 0) -> int:
    """User-picked threshold (Claude's "Auto-compact at") or a share of the window.
    Never below `floor` (the fixed per-turn cost: reserved sources + answer + headroom),
    otherwise a small threshold would compact on every single turn."""
    auto = int(window * ratio)
    choice = user_choice if user_choice and 0 < user_choice < window else auto
    return max(choice, min(floor, window))


def measure_context(
    *,
    window: int,
    threshold: int,
    system_prompt: str,
    instructions: str,
    memories: Sequence[str],
    summary: str,
    messages: Sequence[dict[str, str]],
    sources_budget: int,
    output_reserve: int,
    counter: Counter = count_tokens,
) -> ContextUsage:
    return ContextUsage(
        window=window,
        threshold=threshold,
        system=counter(system_prompt),
        instructions=counter(instructions) if instructions else 0,
        memory=sum(counter(m) + 2 for m in memories),
        summary=counter(summary) if summary else 0,
        messages=message_tokens(messages, counter),
        sources_reserved=sources_budget,
        output_reserved=output_reserve,
    )


def split_for_compaction(
    messages: Sequence[dict[str, str]], keep_recent_turns: int
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """(messages to fold into the summary, messages kept verbatim). A turn = user + assistant."""
    keep = max(0, 2 * keep_recent_turns)
    if len(messages) <= keep:
        return [], list(messages)
    cut = len(messages) - keep
    return list(messages[:cut]), list(messages[cut:])


def trim_to_budget(
    messages: Sequence[dict[str, str]], budget: int, counter: Counter = count_tokens
) -> list[dict[str, str]]:
    """Safety net: newest messages that fit `budget` (used if compaction is unavailable)."""
    kept: list[dict[str, str]] = []
    total = 0
    for m in reversed(messages):
        t = counter(m["content"]) + 4
        if total + t > budget:
            break
        kept.append(m)
        total += t
    kept.reverse()
    # never start the window with an orphan assistant reply
    while kept and kept[0]["role"] == "assistant":
        kept.pop(0)
    return kept


def select_memories(
    memories: Sequence[str], budget: int, counter: Counter = count_tokens
) -> list[str]:
    """Newest-first memories that fit the memory token budget (input is newest first)."""
    out: list[str] = []
    total = 0
    for m in memories:
        t = counter(m) + 2
        if total + t > budget:
            break
        out.append(m)
        total += t
    return out


_PII = re.compile(
    r"(\b[\w.+-]+@[\w-]+\.[\w.]+\b)|(\+?\d[\d\s().-]{7,}\d)|(\b(?:sk|pk|api|key|token)[-_][A-Za-z0-9]{8,})",
    re.IGNORECASE,
)


def _norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.casefold()).strip()


def parse_memories(raw: str, existing: Sequence[str], max_new: int = 3) -> list[str]:
    """Parse the extractor's JSON array defensively; drop duplicates, PII and junk."""
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    seen = {_norm(e) for e in existing}
    out: list[str] = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, str):
            continue
        text = " ".join(item.split())
        if not 3 <= len(text) <= 200 or _PII.search(text):
            continue
        key = _norm(text)
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
        if len(out) >= max_new:
            break
    return out


def fallback_summary(summary: str, turns: Sequence[dict[str, str]], max_chars: int = 2000) -> str:
    """Deterministic compaction when no LLM is available (offline/fake mode)."""
    lines = [summary] if summary else []
    lines += [f"{m['role']}: {' '.join(m['content'].split())[:160]}" for m in turns]
    text = "\n".join(lines)
    return text[-max_chars:]
