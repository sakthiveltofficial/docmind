"""agentkit: signed scopes, the docs MCP server's access control, and the A2A protocol."""

from __future__ import annotations

import base64
import json
import time

import httpx
import pytest
from agentkit.a2a import A2AClient, A2AError, AgentCard, a2a_app
from agentkit.contracts import AgentReport, AgentTask
from agentkit.mcp_tools import SCOPE_META_KEY
from agentkit.react import Emit
from agentkit.scope import ScopeError, sign_scope, verify_scope
from agentkit.servers.docs import DocsBackend, docs_server
from agentkit.testing import COLLECTION, memory_retrieval
from mcp.shared.memory import create_connected_server_and_client_session as connect
from rag_core.domain.models import AccessScope

pytestmark = pytest.mark.unit
SECRET = "test-secret"
STAFF = AccessScope("acme", frozenset({"tenant:acme"}))
FILES = {"refund": "refund.md", "security": "security.md"}


def test_scope_token_round_trips_and_rejects_tampering_and_expiry():
    token = sign_scope(STAFF, FILES, SECRET, 60)
    signed = verify_scope(token, SECRET)
    assert signed.scope == STAFF and signed.files == FILES

    body, mac = token.split(".")
    forged = json.loads(base64.urlsafe_b64decode(body + "=="))
    forged["principals"].append("group:/acme/hr")
    forged_body = base64.urlsafe_b64encode(json.dumps(forged).encode()).rstrip(b"=").decode()
    with pytest.raises(ScopeError):
        verify_scope(f"{forged_body}.{mac}", SECRET)  # widened scope, old signature
    with pytest.raises(ScopeError):
        verify_scope(token, "another-secret")
    with pytest.raises(ScopeError):
        verify_scope(sign_scope(STAFF, FILES, SECRET, -1), SECRET)


async def _docs():
    backend = DocsBackend(
        retrieval=await memory_retrieval(), collection=COLLECTION, scope_secret=SECRET
    )
    return docs_server(backend)


async def test_docs_tools_need_a_signed_scope_and_stay_inside_it():
    server = await _docs()
    async with connect(server) as session:
        names = [t.name for t in (await session.list_tools()).tools]
        assert names == ["search_documents", "read_file", "list_files"]

        no_token = await session.call_tool("search_documents", {"query": "salary"})
        assert no_token.isError and "scope token" in no_token.content[0].text

        meta = {SCOPE_META_KEY: sign_scope(STAFF, FILES, SECRET, 60)}
        found = await session.call_tool(
            "search_documents", {"query": "salary band L4 pays"}, meta=meta
        )
        text = found.content[0].text
        assert "CANARY-HR" not in text  # HR file is outside this user's ACL

        outside = await session.call_tool("read_file", {"file": "salaries.md"}, meta=meta)
        assert "No such file in this chat" in outside.content[0].text

        inside = await session.call_tool("read_file", {"file": "refund.md"}, meta=meta)
        assert "14 days" in inside.content[0].text


def _card() -> AgentCard:
    return AgentCard(name="echo", description="Echoes the task.", url="http://echo")


async def _echo(task: AgentTask, emit: Emit) -> AgentReport:
    emit({"type": "step", "action": "search", "input": task.task})
    emit({"type": "step", "action": "read", "input": "file.md"})
    return AgentReport(agent="echo", note=f"got: {task.task}")


async def test_a2a_card_and_message_send_round_trip():
    app = a2a_app(_card(), _echo, token="svc")
    transport = httpx.ASGITransport(app=app)
    client = A2AClient("http://echo", "svc", transport=transport)

    card = await client.card()
    assert card.name == "echo" and card.protocolVersion.startswith("0.3")
    report = await client.send(AgentTask(task="hello", question="q", scope_token="t"))
    assert report.note == "got: hello"

    with pytest.raises(A2AError):
        await A2AClient("http://echo", "wrong", transport=transport).send(
            AgentTask(task="x", question="q", scope_token="t")
        )

    async with httpx.AsyncClient(transport=transport, base_url="http://echo") as http:
        bad = await http.post(
            "/",
            headers={"Authorization": "Bearer svc"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tasks/cancel", "params": {}},
        )
        assert bad.json()["error"]["code"] == -32601


async def test_a2a_handler_failures_become_json_rpc_errors():
    async def boom(task: AgentTask, emit: Emit) -> AgentReport:
        raise RuntimeError("model gateway down")

    client = A2AClient(
        "http://echo", "svc", transport=httpx.ASGITransport(app=a2a_app(_card(), boom, token="svc"))
    )
    with pytest.raises(A2AError, match="model gateway down"):
        await client.send(AgentTask(task="x", question="q", scope_token="t"))
    with pytest.raises(A2AError, match="model gateway down"):
        await client.stream(AgentTask(task="x", question="q", scope_token="t"), _ignore)


async def _ignore(_: dict) -> None:
    return None


async def test_a2a_message_stream_delivers_steps_then_the_report():
    client = A2AClient(
        "http://echo",
        "svc",
        transport=httpx.ASGITransport(app=a2a_app(_card(), _echo, token="svc")),
    )
    assert (await client.card()).capabilities["streaming"] is True
    seen: list[dict] = []

    async def on_event(e: dict) -> None:
        seen.append(e)

    report = await client.stream(AgentTask(task="hello", question="q", scope_token="t"), on_event)
    assert [e["action"] for e in seen] == ["search", "read"]
    assert report.note == "got: hello"


def test_scope_expiry_is_in_the_future():
    assert verify_scope(sign_scope(STAFF, {}, SECRET, 30), SECRET).expires_at > time.time()
