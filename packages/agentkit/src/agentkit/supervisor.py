"""The supervisor: reads the request and delegates sub-tasks to specialist agents through
tool calls (ask_rag_agent, ask_research_agent, ...), then finishes. It never answers itself:
the passages its agents chose go to the writer.

This loop is written once and runs in two places:
  * in query-api (agent_runtime=inprocess): plan() calls the LLM, delegate() runs the agent
    in the same process;
  * in a Temporal workflow (agent_runtime=temporal): plan() and delegate() are activities,
    so every LLM call and every A2A call is recorded and retried, and a crashed worker
    resumes the turn where it stopped. The loop itself is deterministic, as Temporal needs.

If the supervisor finishes without delegating, the first agent (RAG) still runs on the
request: every answer must be grounded in the user's files.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from rag_core.domain.models import RetrievedChunk
from rag_core.ports import LLMUsage, ToolTurn
from rag_core.prompts import SUPERVISOR_SYSTEM, build_conversation

from agentkit.contracts import (
    AgentInfo,
    AgentReport,
    AgentTask,
    SupervisorRequest,
    SupervisorResult,
    Usage,
)
from agentkit.react import Emit, ReActAgent, Tool, ToolResult, TurnContext

Plan = Callable[[list[dict[str, Any]], list[dict[str, Any]], int], Awaitable[ToolTurn]]
Delegate = Callable[[AgentInfo, AgentTask], Awaitable[AgentReport]]


class _Planner:
    """Lets the ReAct loop call `plan` as if it were an LLM."""

    def __init__(self, plan: Plan) -> None:
        self._plan = plan

    async def call_tools(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], max_tokens: int
    ) -> ToolTurn:
        return await self._plan(messages, tools, max_tokens)


def _summary(ctx: TurnContext, sids: list[str], agent: str, note: str) -> str:
    if not sids:
        return f"The {agent} agent found nothing relevant." + (f" Note: {note}" if note else "")
    lines = [
        f"The {agent} agent selected {len(sids)} passage(s). The writer gets every passage in "
        "full; long ones are shortened here with '…'."
    ]
    for s in sids[:12]:
        c = ctx.notes.by_sid[s]
        text = " ".join(c.text.split())
        more = "…" if len(text) > 900 else ""
        lines.append(f"- [{s}] {c.filename or c.doc_id}: {text[:900]}{more}")
    return "\n".join(lines)


async def run_supervisor(
    req: SupervisorRequest,
    agents: list[AgentInfo],
    *,
    plan: Plan,
    delegate: Delegate,
    emit: Emit,
    replay_agent_steps: bool,
) -> SupervisorResult:
    """`replay_agent_steps`: emit each agent's steps when its report arrives (remote agents);
    in-process agents already emitted them live."""
    ctx = TurnContext(emit=emit)
    selected: list[str] = []
    delegations = 0
    workspace = req.workspace or "(no workspace details)"

    async def delegate_to(agent: AgentInfo, task_text: str) -> list[str]:
        nonlocal delegations
        delegations += 1
        emit({"type": "agent", "agent": agent.name, "task": task_text[:200]})
        budget = req.agent_budget
        if agent.name == "research":
            budget = budget.model_copy(update={"max_tool_calls": req.research_max_tool_calls})
        report = await delegate(
            agent,
            AgentTask(
                task=task_text,
                model=req.model,
                question=req.question,
                workspace=workspace,
                scope_token=req.scope_token,
                reranked=req.reranked,
                min_relevance=req.min_relevance,
                budget=budget,
            ),
        )
        ctx.usage.input_tokens += report.usage.input_tokens
        ctx.usage.output_tokens += report.usage.output_tokens
        for step in report.steps:
            ctx.trail.append(step)
            if replay_agent_steps:
                emit({"type": "step", **step})
        sids = [ctx.notes.add(c) for c in report.evidence]
        selected.extend(s for s in sids if s not in selected)
        return sids

    def ask_tool(agent: AgentInfo) -> Tool:
        async def run(args: dict[str, Any], _: TurnContext) -> ToolResult:
            task_text = str(args.get("task") or req.question).strip()[:1000]
            sids = await delegate_to(agent, task_text)
            return ToolResult(_summary(ctx, sids, agent.name, ""))

        return Tool(
            f"ask_{agent.name}_agent",
            agent.description,
            {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "A self-contained sub-task."}
                },
                "required": ["task"],
            },
            run,
        )

    async def workspace_info(args: dict[str, Any], _: TurnContext) -> ToolResult:
        """Facts about this chat/project and its files, as a citable source for the writer."""
        card = RetrievedChunk(
            point_id="workspace",
            doc_id="workspace",
            text=workspace,
            filename="This chat",
            kind="workspace",
        )
        sid = ctx.notes.add(card)
        if sid not in selected:
            selected.append(sid)
        rec = {"agent": "supervisor", "action": "workspace", "input": "", "found": 1}
        ctx.trail.append(rec)
        emit({"type": "step", **rec})
        return ToolResult(f"[{sid}] added as a source:\n{workspace}")

    async def finish(args: dict[str, Any], _: TurnContext) -> ToolResult:
        return ToolResult("Done.", None, True, None)

    general = False

    async def answer_directly(args: dict[str, Any], _: TurnContext) -> ToolResult:
        nonlocal general
        general = True
        rec = {"agent": "supervisor", "action": "general", "input": "", "found": 0}
        ctx.trail.append(rec)
        emit({"type": "step", **rec})
        return ToolResult("The writer will answer directly.", None, True, None)

    roster = "\n".join(f"- ask_{a.name}_agent: {a.description}" for a in agents)
    boss = ReActAgent(
        name="supervisor",
        description="",
        system=SUPERVISOR_SYSTEM.format(agents=roster or "(none)", workspace=workspace),
        tools=[
            *(ask_tool(a) for a in agents),
            Tool(
                "workspace_info",
                "Adds the facts about this chat (standalone or project chat, project name, and "
                "every file with where it came from) as a source for the answer. Use it for "
                "questions about the chat, the project or which documents are available.",
                {"type": "object", "properties": {}},
                workspace_info,
            ),
            # Listed after the agents: the offline policy (tests) always asks the first agent.
            Tool(
                "answer_directly",
                "The request does not need the user's files or the web: greetings and small "
                "talk, general knowledge, explanations, writing or coding help, maths, questions "
                "about you, asking you to remember something about the user, or questions about "
                "the user themselves (their name, role, preferences, what they said earlier: "
                "the writer has their memory and the conversation). Ends the turn; "
                "the writer answers without sources. Never use it for anything about the "
                "user's documents, organisation, policies, people or data.",
                {"type": "object", "properties": {}},
                answer_directly,
            ),
            Tool("finish", "All sub-tasks are done.", {"type": "object", "properties": {}}, finish),
        ],
        max_steps=req.budget.max_steps,
        max_calls=req.budget.max_delegations,
    )
    emit({"type": "status", "stage": "planning"})
    await boss.run(
        _Planner(plan),  # type: ignore[arg-type]
        build_conversation(req.question, req.history, req.summary),
        ctx,
        req.budget.step_max_tokens,
    )
    # Never answer a document question ungrounded: if the supervisor neither delegated nor
    # chose a general answer, ask the first agent (RAG) anyway.
    if delegations == 0 and not selected and agents and not general and req.has_files:
        await delegate_to(agents[0], req.question)
    # With no files and no evidence (e.g. "hi" in an empty chat), answer generally instead of
    # refusing; the writer is told there are no files, so it won't invent their contents.
    mode = "general" if not selected and (general or not req.has_files) else "documents"

    usage: LLMUsage = ctx.usage
    return SupervisorResult(
        evidence=[ctx.notes.by_sid[s] for s in selected],
        steps=ctx.trail,
        usage=Usage(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens),
        delegations=delegations,
        candidates=len(ctx.notes.by_sid),
        mode=mode,
    )
