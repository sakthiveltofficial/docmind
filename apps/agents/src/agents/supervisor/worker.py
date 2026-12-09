"""Temporal worker for the supervisor workflow. Run as many as you like: Temporal spreads
turns over every worker polling the task queue."""

from __future__ import annotations

from temporalio.client import Client
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.worker import Worker
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions

from agents.config import settings_for
from agents.supervisor.activities import SupervisorActivities
from agents.supervisor.workflow import SupervisorTurn

# Our own packages are deterministic data + logic; load them once, outside the sandbox.
PASSTHROUGH = ("agentkit", "agents", "rag_core", "rag_adapters", "rag_observability", "pydantic")


def build_worker(client: Client, task_queue: str, activities: SupervisorActivities) -> Worker:
    return Worker(
        client,
        task_queue=task_queue,
        workflows=[SupervisorTurn],
        activities=[activities.plan_step, activities.discover_agents, activities.delegate],
        workflow_runner=SandboxedWorkflowRunner(
            restrictions=SandboxRestrictions.default.with_passthrough_modules(*PASSTHROUGH)
        ),
    )


async def run_worker() -> None:
    s = settings_for("agent-supervisor")
    client = await Client.connect(
        s.temporal_address, namespace=s.temporal_namespace, data_converter=pydantic_data_converter
    )
    await build_worker(client, s.temporal_task_queue, SupervisorActivities(s)).run()
