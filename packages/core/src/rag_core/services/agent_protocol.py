"""Helpers for agent tool calls: resolving the model's arguments safely, and a deterministic
policy for offline models and tests.

Tool arguments come from the model, so they are untrusted input: a file name only resolves
to a file inside the turn's scope, and everything malformed degrades to a safe default.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

from rag_core.ports import ToolCall, ToolTurn


def match_file(name: str, files: dict[str, str]) -> str | None:
    """Resolve a file the model named to a doc_id in scope ({doc_id: filename}).
    Only files in scope can match: the model cannot reach anything else."""
    want = str(name or "").strip().strip("'\"").lower()
    if not want:
        return None
    for doc_id, filename in files.items():
        if want in (doc_id.lower(), filename.lower()):
            return doc_id
    hits = [d for d, f in files.items() if want in f.lower() or f.lower() in want]
    return hits[0] if len(hits) == 1 else None


_ID = re.compile(r"S\d+", re.IGNORECASE)


def evidence_ids(arguments: dict[str, Any]) -> list[str] | None:
    """Passage ids from a finish() call; None when the model gave none at all."""
    raw = arguments.get("evidence")
    if raw is None:
        return None
    items = raw if isinstance(raw, list) else [raw]
    out: list[str] = []
    for item in items:
        for m in _ID.findall(str(item)):
            if m.upper() not in out:
                out.append(m.upper())
    return out


def int_arg(arguments: dict[str, Any], key: str, default: int) -> int:
    try:
        return max(1, int(arguments.get(key, default) or default))
    except (TypeError, ValueError):
        return default


def offline_tool_turn(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ToolTurn:
    """Deterministic policy for offline models and tests: call the first working tool with
    the request, then finish without naming evidence (the caller then keeps passages that
    pass the relevance threshold)."""
    names = [t["function"]["name"] for t in tools]
    if any(m.get("role") == "tool" for m in messages):
        calls = [ToolCall(id=_id(), name="finish", arguments={})] if "finish" in names else []
        return ToolTurn(tool_calls=calls)
    work = [n for n in names if n not in ("finish", "list_files")]
    if not work:
        return ToolTurn()
    request = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
    text = str(request).split("Original request:")[0].removeprefix("Task:").strip()[:500]
    return ToolTurn(
        tool_calls=[ToolCall(id=_id(), name=work[0], arguments={"query": text, "task": text})]
    )


def _id() -> str:
    return f"call_{uuid.uuid4().hex[:12]}"
