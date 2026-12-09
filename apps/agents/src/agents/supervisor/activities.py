"""Temporal activities: everything the supervisor workflow does that talks to the outside
world. Temporal records each result, retries failures with backoff, and on replay reuses
the recorded result instead of calling again."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable
from typing import Any, TypeVar

import httpx
from agentkit.a2a import A2AClient
from agentkit.contracts import AgentInfo, AgentReport, AgentTask
from pydantic import BaseModel
from rag_core.config import Settings
from rag_core.ports import ToolTurn
from rag_observability import get_logger
from temporalio import activity

from agents.config import LLMs

log = get_logger(__name__)
T = TypeVar("T")
HEARTBEAT_EVERY = 3.0
AGENT_STEP_SIGNAL = "agent_step"


async def heartbeating[T](work: Awaitable[T]) -> T:
    """Heartbeat while a long call runs. If this worker dies, Temporal notices within the
    activity's heartbeat timeout and retries on another worker, instead of waiting for the
    whole start-to-close timeout."""
    task = asyncio.ensure_future(work)
    while True:
        done, _ = await asyncio.wait({task}, timeout=HEARTBEAT_EVERY)
        if done:
            return task.result()
        activity.heartbeat()


def _own_workflow() -> Any:
    """Handle to the workflow this activity runs for (None when called directly, in tests)."""
    try:
        return activity.client().get_workflow_handle(activity.info().workflow_id)
    except RuntimeError:
        return None


class PlanInput(BaseModel):
    model: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    max_tokens: int


class DelegateInput(BaseModel):
    agent: AgentInfo
    task: AgentTask


class SupervisorActivities:
    DISCOVERY_TTL = 30.0

    def __init__(
        self,
        settings: Settings,
        llms: LLMs | None = None,
        transport: httpx.AsyncBaseTransport | None = None,  # tests: in-process agents
    ) -> None:
        self._s = settings
        self._llms = llms or LLMs(settings)
        self._transport = transport
        self._agents: list[AgentInfo] = []
        self._discovered_at = float("-inf")  # never: monotonic() can be < TTL right after boot

    @activity.defn(name="plan_step")
    async def plan_step(self, inp: PlanInput) -> ToolTurn:
        """One supervisor LLM call with its tools."""
        llm = self._llms.get(inp.model)
        return await heartbeating(llm.call_tools(inp.messages, inp.tools, inp.max_tokens))

    @activity.defn(name="discover_agents")
    async def discover_agents(self) -> list[AgentInfo]:
        """Read the agent cards of the configured A2A agents; keep those with skills.
        Order matters: the first agent (RAG) is the fallback when nobody was asked."""
        if time.monotonic() - self._discovered_at < self.DISCOVERY_TTL:
            return self._agents
        found: list[AgentInfo] = []
        for url in [u.strip() for u in self._s.a2a_agent_urls.split(",") if u.strip()]:
            try:
                card = await self._client(url, timeout=5).card()
            except Exception as exc:
                log.warning("agent_unreachable", url=url, error=str(exc))
                continue
            if card.skills:
                found.append(card.info().model_copy(update={"url": url}))
        self._agents, self._discovered_at = found, time.monotonic()
        return found

    @activity.defn(name="delegate")
    async def delegate(self, inp: DelegateInput) -> AgentReport:
        """Send a task to an agent over A2A (message/stream) and wait for its report. Each
        step the agent reports is signalled to this turn's workflow as it happens, so the
        browser sees the agent work live, not only when it finishes."""
        workflow = _own_workflow()

        async def forward(event: dict[str, Any]) -> None:
            if workflow is not None and event.get("type") == "step":
                try:
                    await workflow.signal(AGENT_STEP_SIGNAL, event)
                except Exception as exc:  # progress is best effort; the report still counts
                    log.warning("agent_step_signal_failed", error=str(exc))

        return await heartbeating(self._client(inp.agent.url).stream(inp.task, forward))

    def _client(self, url: str, timeout: float = 180.0) -> A2AClient:
        return A2AClient(
            url, self._s.agent_service_token, timeout=timeout, transport=self._transport
        )
