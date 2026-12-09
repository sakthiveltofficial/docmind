"""SupervisorTurn: one chat turn's agent work as a durable Temporal workflow.

    discover_agents ─► loop: plan_step (LLM) ─► delegate (A2A) ... ─► result
                                       events (query) ─► query-api ─► browser

The loop is agentkit.supervisor.run_supervisor, the same code query-api runs in process.
Here its two side effects are activities: if a worker dies mid-turn, another worker replays
the workflow from history, reusing every finished LLM and agent call, and carries on.

Progress for the UI is kept in the workflow and read with the `events` query. Agents stream
their steps (A2A message/stream); the delegate activity signals each one here as it happens.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from temporalio import workflow
from temporalio.common import RetryPolicy

with workflow.unsafe.imports_passed_through():
    from agentkit.contracts import (
        AgentInfo,
        AgentReport,
        AgentTask,
        SupervisorRequest,
        SupervisorResult,
    )
    from agentkit.supervisor import run_supervisor
    from rag_core.ports import ToolTurn

    from agents.supervisor.activities import (
        AGENT_STEP_SIGNAL,
        DelegateInput,
        PlanInput,
        SupervisorActivities,
    )

LLM_RETRY = RetryPolicy(initial_interval=timedelta(seconds=1), maximum_attempts=3)
AGENT_RETRY = RetryPolicy(initial_interval=timedelta(seconds=2), maximum_attempts=3)
# Long activities heartbeat every few seconds: a dead worker is detected within this window.
HEARTBEAT = timedelta(seconds=15)


@workflow.defn(name="SupervisorTurn")
class SupervisorTurn:
    def __init__(self) -> None:
        self._events: list[dict[str, Any]] = []
        self._live_steps = 0  # steps of the current delegation already shown via signal

    @workflow.signal(name=AGENT_STEP_SIGNAL)
    def agent_step(self, step: dict[str, Any]) -> None:
        self._events.append(step)
        self._live_steps += 1

    def _emit(self, event: dict[str, Any]) -> None:
        """run_supervisor replays an agent's steps from its report. Skip the ones that were
        already shown live; show the rest (an agent that does not stream)."""
        if event.get("type") == "agent":
            self._live_steps = 0
        elif event.get("type") == "step" and self._live_steps > 0:
            self._live_steps -= 1
            return
        self._events.append(event)

    @workflow.query
    def events(self, since: int) -> list[dict[str, Any]]:
        return self._events[since:]

    @workflow.run
    async def run(self, req: SupervisorRequest) -> SupervisorResult:
        agents = await workflow.execute_activity_method(
            SupervisorActivities.discover_agents,
            start_to_close_timeout=timedelta(seconds=20),
            retry_policy=LLM_RETRY,
        )

        async def plan(
            messages: list[dict[str, Any]], tools: list[dict[str, Any]], max_tokens: int
        ) -> ToolTurn:
            return await workflow.execute_activity_method(
                SupervisorActivities.plan_step,
                PlanInput(model=req.model, messages=messages, tools=tools, max_tokens=max_tokens),
                start_to_close_timeout=timedelta(seconds=90),
                heartbeat_timeout=HEARTBEAT,
                retry_policy=LLM_RETRY,
            )

        async def delegate(agent: AgentInfo, task: AgentTask) -> AgentReport:
            return await workflow.execute_activity_method(
                SupervisorActivities.delegate,
                DelegateInput(agent=agent, task=task),
                start_to_close_timeout=timedelta(seconds=180),
                heartbeat_timeout=HEARTBEAT,
                retry_policy=AGENT_RETRY,
            )

        return await run_supervisor(
            req,
            agents,
            plan=plan,
            delegate=delegate,
            emit=self._emit,
            replay_agent_steps=True,
        )
