"""The supervisor graph node: sign the turn's access scope, run the supervisor on the agent
runtime, and hand the evidence to `authorize` and the writer."""

from __future__ import annotations

from typing import Any

from agentkit.contracts import Budget, SupervisorBudget, SupervisorRequest
from agentkit.scope import sign_scope
from langchain_core.runnables import RunnableConfig
from rag_core.ports import LLMUsage
from rag_observability import get_logger

from query_api.agents.runtime import build_runtime
from query_api.graph.nodes import _deps, _emit, traced
from query_api.graph.state import ChatState

log = get_logger(__name__)


@traced("supervisor")
async def supervisor(state: ChatState, config: RunnableConfig) -> dict[str, Any]:
    deps = _deps(config)
    st = deps.settings
    files: dict[str, str] = dict(state.get("scope_files") or {})
    if not files:  # tests and older callers: derive the list from the index
        chunks = await deps.retrieval.read(state["scope"], deps.collection, 2000)
        files = {c.doc_id: c.filename or c.doc_id for c in chunks}
    file_list = "\n".join(f"- {f}" for f in sorted(files.values())[:60]) or "(none)"
    req = SupervisorRequest(
        question=state["question"],
        model=deps.llm.model_id,
        history=state.get("history") or [],
        summary=state.get("summary") or "",
        workspace=state.get("workspace") or f"Files:\n{file_list}",
        scope_token=sign_scope(
            state["scope"], files, st.agent_scope_secret, st.agent_scope_ttl_seconds
        ),
        reranked=deps.reranker_enabled,
        min_relevance=st.min_relevance_score,
        budget=SupervisorBudget(
            max_steps=st.supervisor_max_steps,
            max_delegations=st.supervisor_max_delegations,
            step_max_tokens=st.agent_step_max_tokens,
        ),
        agent_budget=Budget(
            max_steps=st.agent_max_steps,
            max_tool_calls=st.agent_max_tool_calls,
            step_max_tokens=st.agent_step_max_tokens,
        ),
        research_max_tool_calls=st.research_max_tool_calls,
        has_files=bool(files),
    )
    result = await build_runtime(deps, deps.llm).run(req, _emit)
    log.info(
        "supervisor_done",
        runtime=st.agent_runtime,
        delegations=result.delegations,
        steps=len(result.steps),
        seen=result.candidates,
        evidence=len(result.evidence),
    )
    return {
        "agent": "supervisor",
        "chunks": result.evidence,
        "agent_steps": result.steps,
        "agent_usage": LLMUsage(
            input_tokens=result.usage.input_tokens, output_tokens=result.usage.output_tokens
        ),
        "candidates": result.candidates,
        "mode": result.mode,
        "has_files": bool(files),
    }


def after_supervisor(state: ChatState) -> str:
    return "generate_general" if state.get("mode") == "general" else "authorize"


def after_authorize(state: ChatState) -> str:
    return "generate" if state.get("chunks") else "respond_refusal"
