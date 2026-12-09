"""A small ReAct engine shared by every agent: the model picks tools by native function
calling, sees each result, and decides to continue or finish.

Tool arguments come from the model and tool results come from documents, so both are
untrusted: tools validate their input and only reach data through a signed access scope.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from rag_core.domain.models import RetrievedChunk
from rag_core.ports import LLM, LLMUsage, ToolCall

PASSAGE_CHARS = 1200

Emit = Callable[[dict[str, Any]], None]


class Notebook:
    """Every passage any agent saw this turn, numbered S1, S2, ... across agents."""

    def __init__(self) -> None:
        self.by_sid: dict[str, RetrievedChunk] = {}
        self._sid_of: dict[str, str] = {}
        self.read_sids: set[str] = set()

    def add(self, chunk: RetrievedChunk, *, read: bool = False) -> str:
        sid = self._sid_of.get(chunk.point_id)
        if sid is None:
            sid = f"S{len(self.by_sid) + 1}"
            self._sid_of[chunk.point_id] = sid
            self.by_sid[sid] = chunk
        if read:
            self.read_sids.add(sid)
        return sid

    def render(
        self, chunks: list[RetrievedChunk], *, read: bool = False, scores: bool = True
    ) -> str:
        if not chunks:
            return "No passages found."
        out = []
        for c in chunks:
            sid = self.add(c, read=read)
            where = [c.filename or c.doc_id]
            if c.page:
                where.append(f"p.{c.page}")
            if c.chunk_index is not None:
                where.append(f"passage {c.chunk_index + 1}")
            if scores:
                where.append(f"relevance {c.score:.2f}")
            out.append(f"[{sid}] {' · '.join(where)}\n{c.text.strip()[:PASSAGE_CHARS]}")
        return "\n\n".join(out)


def no_emit(event: dict[str, Any]) -> None:
    """Default event sink for agents that run where nobody is watching live."""


@dataclass
class TurnContext:
    """What one agent run shares with its tools: the notebook, the step trail, token usage
    and a sink for live UI events."""

    notes: Notebook = field(default_factory=Notebook)
    emit: Emit = no_emit
    trail: list[dict[str, Any]] = field(default_factory=list)
    usage: LLMUsage = field(default_factory=LLMUsage)


@dataclass
class ToolResult:
    text: str
    record: dict[str, Any] | None = None  # shown to the user as a step
    finish: bool = False
    evidence: list[str] | None = None  # passage ids the agent says support the answer


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    run: Callable[[dict[str, Any], TurnContext], Awaitable[ToolResult]]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class AgentResult:
    evidence: list[str] | None  # passage ids named at finish; None if it never finished
    note: str = ""


class ReActAgent:
    def __init__(
        self,
        *,
        name: str,
        description: str,
        system: str,
        tools: list[Tool],
        max_steps: int,
        max_calls: int = 8,
    ) -> None:
        self.max_calls = max_calls  # models may emit several tool calls per step: cap the total
        self.name = name
        self.description = description
        self.system = system
        self.tools = {t.name: t for t in tools}
        self.max_steps = max_steps

    @property
    def available(self) -> bool:
        """An agent with no tools has nothing to contribute yet."""
        return any(n != "finish" for n in self.tools)

    async def run(
        self, llm: LLM, messages: list[dict[str, Any]], ctx: TurnContext, max_tokens: int
    ) -> AgentResult:
        msgs = [{"role": "system", "content": self.system}, *messages]
        schemas = [t.schema() for t in self.tools.values()]
        calls_made = 0
        for _ in range(self.max_steps):
            ctx.emit({"type": "status", "stage": "thinking", "agent": self.name})
            turn = await llm.call_tools(msgs, schemas, max_tokens)
            if turn.usage:
                ctx.usage.input_tokens += turn.usage.input_tokens
                ctx.usage.output_tokens += turn.usage.output_tokens
            if not turn.tool_calls:
                return AgentResult(evidence=None, note=turn.text[:1000])
            msgs.append(_assistant(turn.text, turn.tool_calls))
            done: AgentResult | None = None
            for call in turn.tool_calls:
                tool = self.tools.get(call.name)
                if call.name != "finish" and calls_made >= self.max_calls:
                    res = ToolResult("Tool budget used up: call finish now with what you have.")
                elif tool is None:
                    res = ToolResult(f"Unknown tool {call.name!r}.")
                else:
                    calls_made += call.name != "finish"
                    res = await tool.run(call.arguments, ctx)
                if res.record:
                    record = {"agent": self.name, **res.record}
                    ctx.trail.append(record)
                    ctx.emit({"type": "step", **record})
                if res.finish:
                    done = AgentResult(evidence=res.evidence, note=turn.text[:1000])
                msgs.append({"role": "tool", "tool_call_id": call.id, "content": res.text})
            if done is not None:
                return done
            if calls_made >= self.max_calls + 2:  # ignored the budget twice: stop here
                break
        return AgentResult(evidence=None, note="Step budget used up.")


def _assistant(text: str, calls: list[ToolCall]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": text or None,
        "tool_calls": [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
            }
            for c in calls
        ],
    }
