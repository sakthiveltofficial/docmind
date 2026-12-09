"""The distributed path end to end, in one process:

    supervisor (activities) --A2A--> rag agent service --MCP--> docs server --> retrieval

First without Temporal (the supervisor loop calling the activities directly), then as a real
Temporal workflow on a local test server (integration: it downloads the server once).
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager

import pytest
from agentkit.agents import RAG, RESEARCH
from agentkit.contracts import SupervisorRequest, SupervisorResult
from agentkit.scope import sign_scope
from agentkit.servers.docs import DocsBackend, docs_server
from agentkit.servers.web import web_server
from agentkit.supervisor import run_supervisor
from agentkit.testing import COLLECTION, RoutingTransport, memory_retrieval
from agents.a2a_service import agent_app
from agents.supervisor.activities import DelegateInput, PlanInput, SupervisorActivities
from mcp.shared.memory import create_connected_server_and_client_session
from rag_adapters.llm import ExtractiveLLM
from rag_core.config import Settings
from rag_core.domain.models import AccessScope

SECRET = "scope-secret"
SETTINGS = Settings(
    agent_scope_secret=SECRET,
    agent_service_token="svc-token",
    a2a_agent_urls="http://rag-agent,http://research-agent",
    tavily_api_key=None,
)
STAFF = AccessScope("acme", frozenset({"tenant:acme"}))


class OfflineLLMs:
    """Every alias maps to the deterministic offline model."""

    def get(self, alias: str) -> ExtractiveLLM:
        return ExtractiveLLM()


def _connector(server):
    @asynccontextmanager
    async def connect():
        async with create_connected_server_and_client_session(server) as session:
            yield session

    return connect


async def services() -> RoutingTransport:
    docs = docs_server(
        DocsBackend(retrieval=await memory_retrieval(), collection=COLLECTION, scope_secret=SECRET)
    )
    rag = agent_app(
        RAG,
        public_url="http://rag-agent",
        mcp_url="",
        s=SETTINGS,
        llms=OfflineLLMs(),
        connect=_connector(docs),  # type: ignore[arg-type]
    )
    research = agent_app(  # no web key: its tool server is empty, so it has no skills
        RESEARCH,
        public_url="http://research-agent",
        mcp_url="",
        s=SETTINGS,
        llms=OfflineLLMs(),
        connect=_connector(web_server(None)),  # type: ignore[arg-type]
    )
    return RoutingTransport({"rag-agent": rag, "research-agent": research})


def request(question: str) -> SupervisorRequest:
    files = {"refund": "refund.md", "security": "security.md"}
    return SupervisorRequest(
        question=question,
        workspace="Standalone chat. Files: refund.md, security.md",
        scope_token=sign_scope(STAFF, files, SECRET, 60),
    )


def check(result: SupervisorResult) -> None:
    assert result.delegations == 1
    assert [c.doc_id for c in result.evidence][:1] == ["refund"]
    assert all(c.doc_id != "salaries" for c in result.evidence)
    actions = [(s["agent"], s["action"]) for s in result.steps]
    assert actions[0] == ("rag", "search")


@pytest.mark.unit
async def test_supervisor_delegates_over_a2a_to_an_agent_using_mcp_tools():
    acts = SupervisorActivities(SETTINGS, OfflineLLMs(), transport=await services())  # type: ignore[arg-type]
    agents = await acts.discover_agents()
    assert [a.name for a in agents] == ["rag"]  # research has no skills without a web key

    async def plan(messages, tools, max_tokens):
        return await acts.plan_step(
            PlanInput(model="", messages=messages, tools=tools, max_tokens=max_tokens)
        )

    async def delegate(agent, task):
        return await acts.delegate(DelegateInput(agent=agent, task=task))

    events: list[dict] = []
    result = await run_supervisor(
        request("How many days do refunds take?"),
        agents,
        plan=plan,
        delegate=delegate,
        emit=events.append,
        replay_agent_steps=True,
    )
    check(result)
    assert any(e["type"] == "agent" and e["agent"] == "rag" for e in events)
    assert any(e["type"] == "step" and e["action"] == "search" for e in events)


@pytest.mark.integration
async def test_supervisor_turn_runs_as_a_durable_temporal_workflow():
    from agents.supervisor.worker import build_worker
    from temporalio.contrib.pydantic import pydantic_data_converter
    from temporalio.testing import WorkflowEnvironment

    acts = SupervisorActivities(SETTINGS, OfflineLLMs(), transport=await services())  # type: ignore[arg-type]
    env = await WorkflowEnvironment.start_local(data_converter=pydantic_data_converter)
    async with env, build_worker(env.client, "test-queue", acts):
        handle = await env.client.start_workflow(
            "SupervisorTurn",
            request("How many days do refunds take?"),
            id=f"turn-{uuid.uuid4().hex}",
            task_queue="test-queue",
            result_type=SupervisorResult,
        )
        result = await handle.result()
        events = await handle.query("events", 0)
        history = await handle.fetch_history()
    check(result)
    assert events[0] == {"type": "status", "stage": "planning"}
    assert any(e.get("action") == "search" for e in events)
    # agent steps arrived live (A2A message/stream -> signal) and were not shown twice
    signals = [
        e for e in history.events if e.workflow_execution_signaled_event_attributes.signal_name
    ]
    assert signals, "the delegate activity should signal each agent step as it happens"
    agent_steps = [e for e in events if e["type"] == "step" and e.get("agent") != "supervisor"]
    assert len(agent_steps) == len(signals)


@pytest.mark.unit
async def test_discovery_runs_on_a_freshly_booted_host(monkeypatch: pytest.MonkeyPatch):
    # time.monotonic() counts from boot: on a new CI runner or VM it can be below the
    # discovery TTL (or the agent's skill-cache TTL), which must not be mistaken for
    # "fetched recently".
    from types import SimpleNamespace

    import agents.a2a_service as service
    import agents.supervisor.activities as mod

    booted = SimpleNamespace(monotonic=lambda: 1.0)
    monkeypatch.setattr(mod, "time", booted)
    monkeypatch.setattr(service, "time", booted)
    acts = SupervisorActivities(SETTINGS, OfflineLLMs(), transport=await services())  # type: ignore[arg-type]
    assert [a.name for a in await acts.discover_agents()] == ["rag"]
