"""Serve one specialist agent over A2A.

    python -m agents rag-agent        :8010   tools from the docs MCP server
    python -m agents research-agent   :8011   tools from the web MCP server

Each task opens an MCP session to the agent's tool server, runs the ReAct loop and returns
an AgentReport. Agents keep no state between tasks, so they scale horizontally.

The agent card advertises one skill per MCP tool. An agent whose tool server offers nothing
(the web server without a Tavily key) advertises no skills, and the supervisor skips it.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from typing import Any

from agentkit.a2a import AgentCard, AgentSkill, a2a_app
from agentkit.agents import AgentSpec, run_agent
from agentkit.contracts import AgentReport, AgentTask
from agentkit.mcp_tools import connect_http
from agentkit.react import Emit
from fastapi import Request
from mcp import ClientSession
from rag_core.config import Settings
from rag_observability import get_logger

from agents.config import LLMs

log = get_logger(__name__)

Connect = Callable[[], AbstractAsyncContextManager[ClientSession]]


class SkillCache:
    """The tool list of the agent's MCP server, refreshed every minute."""

    TTL = 60.0

    def __init__(self, connect: Connect) -> None:
        self.connect = connect
        self._skills: list[AgentSkill] = []
        self._at = float("-inf")  # never: monotonic() can be < TTL right after boot

    async def get(self) -> list[AgentSkill]:
        if time.monotonic() - self._at > self.TTL:
            try:
                async with self.connect() as session:
                    tools = (await session.list_tools()).tools
                self._skills = [
                    AgentSkill(id=t.name, name=t.name, description=t.description or "")
                    for t in tools
                ]
            except Exception as exc:  # tool server down: no skills until it is back
                log.warning("mcp_unreachable", error=str(exc))
                self._skills = []
            self._at = time.monotonic()
        return self._skills


def agent_app(
    spec: AgentSpec,
    *,
    public_url: str,
    mcp_url: str,
    s: Settings,
    llms: LLMs | None = None,
    connect: Connect | None = None,
) -> Any:
    """`llms` and `connect` (how to reach the MCP server) are injectable for tests."""
    models = llms or LLMs(s)
    connect = connect or (lambda: connect_http(mcp_url, s.agent_service_token))
    skills = SkillCache(connect)

    async def handle(task: AgentTask, emit: Emit) -> AgentReport:
        async with connect() as session:
            report = await run_agent(spec, models.get(task.model), task, session, emit)
        log.info(
            "agent_task_done",
            agent=spec.name,
            steps=len(report.steps),
            evidence=len(report.evidence),
        )
        return report

    card = AgentCard(name=spec.name, description=spec.description, url=public_url)
    app = a2a_app(card, handle, token=s.agent_service_token)

    # The card's skills reflect what the tool server offers right now.
    @app.middleware("http")
    async def fresh_skills(request: Request, call_next: Any) -> Any:
        if request.url.path.endswith("agent-card.json"):
            card.skills = await skills.get()
        return await call_next(request)

    return app
