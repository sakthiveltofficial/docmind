"""The specialist agents and how one runs a task.

An agent is a prompt, a description (what the supervisor reads when choosing), and tools
from an MCP server, plus a local `finish(evidence)` tool. `run_agent` is the same code
whether the agent runs in query-api (in-process mode) or as its own A2A service.
"""

from __future__ import annotations

from dataclasses import dataclass

from mcp import ClientSession
from rag_core.ports import LLM
from rag_core.prompts import RAG_AGENT_SYSTEM, RESEARCH_AGENT_SYSTEM
from rag_core.services.agent_protocol import evidence_ids

from agentkit.contracts import AgentInfo, AgentReport, AgentTask, Usage
from agentkit.mcp_tools import mcp_tools
from agentkit.react import Emit, Notebook, ReActAgent, Tool, ToolResult, TurnContext, no_emit


@dataclass(frozen=True)
class AgentSpec:
    name: str
    description: str
    system: str

    def info(self, url: str = "") -> AgentInfo:
        return AgentInfo(name=self.name, description=self.description, url=url)


RAG = AgentSpec(
    name="rag",
    description=(
        "Searches and reads the user's files in this chat or project. Use it for anything "
        "about the documents: facts, summaries, reviews, comparisons."
    ),
    system=RAG_AGENT_SYSTEM,
)

RESEARCH = AgentSpec(
    name="research",
    description=(
        "Searches the public web. Use it ONLY when the user explicitly asks to search the "
        "web or look something up online, or the request is about the outside world and "
        "the files cannot contain the answer. Never for questions about the files."
    ),
    system=RESEARCH_AGENT_SYSTEM,
)


async def _finish(args: dict, ctx: TurnContext) -> ToolResult:
    ids = evidence_ids(args)
    return ToolResult(
        "Done.", {"action": "finish", "input": "", "found": len(ids or [])}, True, ids
    )


FINISH = Tool(
    "finish",
    "Stop when the passages you have are enough, or more searching will not help. List the "
    "ids of the passages that support the task; an empty list means none do.",
    {
        "type": "object",
        "properties": {
            "evidence": {
                "type": "array",
                "items": {"type": "string"},
                "description": 'Passage ids, e.g. ["S1", "S4"].',
            }
        },
        "required": ["evidence"],
    },
    _finish,
)


def select_evidence(
    notes: Notebook, chosen: list[str] | None, seen: list[str], reranked: bool, min_score: float
) -> list[str]:
    """Passage ids an agent named; if it named none (ran out of steps, answered in prose,
    offline model), keep what it read plus search hits above the relevance bar."""
    if chosen is not None:
        picked = [s for s in chosen if s in notes.by_sid]
        if picked or not chosen:  # an explicit empty list means "not in the files"
            return picked
    return [
        s
        for s in seen
        if s in notes.read_sids or not reranked or notes.by_sid[s].score >= min_score
    ]


async def has_tools(session: ClientSession) -> bool:
    return bool((await session.list_tools()).tools)


async def run_agent(
    spec: AgentSpec, llm: LLM, task: AgentTask, session: ClientSession, emit: Emit = no_emit
) -> AgentReport:
    """Run one agent on one task with tools from `session`; return the passages it chose."""
    ctx = TurnContext(emit=emit)
    tools = await mcp_tools(session, task.scope_token)
    if not tools:
        return AgentReport(agent=spec.name, note="This agent has no tools configured.")
    agent = ReActAgent(
        name=spec.name,
        description=spec.description,
        system=spec.system,
        tools=[*tools, FINISH],
        max_steps=task.budget.max_steps,
        max_calls=task.budget.max_tool_calls,
    )
    prompt = f"Task: {task.task}\n\nOriginal request: {task.question}"
    if task.workspace:
        prompt += f"\n\nWorkspace:\n{task.workspace}"
    result = await agent.run(
        llm, [{"role": "user", "content": prompt}], ctx, task.budget.step_max_tokens
    )
    sids = select_evidence(
        ctx.notes, result.evidence, list(ctx.notes.by_sid), task.reranked, task.min_relevance
    )
    return AgentReport(
        agent=spec.name,
        evidence=[ctx.notes.by_sid[s] for s in sids],
        steps=ctx.trail,
        note=result.note,
        usage=Usage(input_tokens=ctx.usage.input_tokens, output_tokens=ctx.usage.output_tokens),
    )
