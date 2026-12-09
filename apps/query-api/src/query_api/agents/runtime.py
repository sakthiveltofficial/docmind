"""Where the supervisor and its agents run.

InProcessRuntime  the supervisor loop and the agents run inside this process; agent tools
                  come from in-memory MCP servers. No extra services: tests and demos.
TemporalRuntime   starts the SupervisorTurn workflow on a Temporal cluster and streams its
                  progress. The workflow runs on agent workers (apps/agents), which call the
                  agent services over A2A; those get their tools from MCP servers over HTTP.

Both run the same supervisor loop (agentkit.supervisor) and the same agents
(agentkit.agents), so switching AGENT_RUNTIME changes where work happens, not what it does.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any, Protocol

from agentkit.agents import RAG, RESEARCH, AgentSpec, run_agent
from agentkit.contracts import (
    AgentInfo,
    AgentReport,
    AgentTask,
    SupervisorRequest,
    SupervisorResult,
)
from agentkit.react import Emit
from agentkit.servers.docs import DocsBackend, docs_server
from agentkit.servers.web import web_server
from agentkit.supervisor import run_supervisor
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session
from rag_core.config import Settings
from rag_core.ports import LLM

from query_api.deps import QueryDeps

# FastMCP logs every request at INFO; in process that is one line per tool call.
logging.getLogger("mcp.server.lowlevel.server").setLevel(logging.WARNING)

WORKFLOW = "SupervisorTurn"  # registered by apps/agents (agents.supervisor.workflow)


class AgentRuntime(Protocol):
    async def run(self, req: SupervisorRequest, emit: Emit) -> SupervisorResult: ...


class InProcessRuntime:
    def __init__(self, deps: QueryDeps, llm: LLM) -> None:
        st = deps.settings
        self._llm = llm
        self._servers: dict[str, FastMCP] = {
            RAG.name: docs_server(
                DocsBackend(
                    retrieval=deps.retrieval,
                    collection=deps.collection,
                    scope_secret=st.agent_scope_secret,
                    search_top_k=st.agent_search_top_k,
                    read_window=st.agent_read_window,
                )
            )
        }
        if st.tavily_api_key:  # the research agent exists only with a web search key
            self._servers[RESEARCH.name] = web_server(st.tavily_api_key, st.web_search_max_results)
        self._specs: dict[str, AgentSpec] = {RAG.name: RAG, RESEARCH.name: RESEARCH}

    async def run(self, req: SupervisorRequest, emit: Emit) -> SupervisorResult:
        agents = [self._specs[name].info() for name in self._servers]

        async def plan(
            messages: list[dict[str, Any]], tools: list[dict[str, Any]], max_tokens: int
        ):  # type: ignore[no-untyped-def]
            return await self._llm.call_tools(messages, tools, max_tokens)

        async def delegate(agent: AgentInfo, task: AgentTask) -> AgentReport:
            async with create_connected_server_and_client_session(self._servers[agent.name]) as s:
                return await run_agent(self._specs[agent.name], self._llm, task, s, emit)

        return await run_supervisor(
            req, agents, plan=plan, delegate=delegate, emit=emit, replay_agent_steps=False
        )


class TemporalRuntime:
    """Runs each turn as a durable workflow. Progress events are read back with a workflow
    query while it runs, so the UI still shows the agents' steps as they happen."""

    POLL_SECONDS = 0.4

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: Any = None
        self._lock = asyncio.Lock()

    async def _connect(self) -> Any:
        async with self._lock:
            if self._client is None:
                from temporalio.client import Client
                from temporalio.contrib.pydantic import pydantic_data_converter

                self._client = await Client.connect(
                    self._settings.temporal_address,
                    namespace=self._settings.temporal_namespace,
                    data_converter=pydantic_data_converter,
                )
        return self._client

    async def run(self, req: SupervisorRequest, emit: Emit) -> SupervisorResult:
        client = await self._connect()
        handle = await client.start_workflow(
            WORKFLOW,
            req,
            id=f"turn-{uuid.uuid4().hex}",
            task_queue=self._settings.temporal_task_queue,
            result_type=SupervisorResult,
        )
        result_task = asyncio.ensure_future(handle.result())
        seen = 0
        while True:
            done = result_task.done()
            try:
                events: list[dict[str, Any]] = await handle.query("events", seen)
            except Exception:  # query can race with completion; the result has everything
                events = []
            for event in events:
                emit(event)
            seen += len(events)
            if done:
                return result_task.result()
            await asyncio.wait({result_task}, timeout=self.POLL_SECONDS)


def build_runtime(deps: QueryDeps, llm: LLM) -> AgentRuntime:
    if deps.settings.agent_runtime == "temporal":
        if deps.agent_runtime is None:
            deps.agent_runtime = TemporalRuntime(deps.settings)
        return deps.agent_runtime  # type: ignore[no-any-return]
    return InProcessRuntime(deps, llm)
