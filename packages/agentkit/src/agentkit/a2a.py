"""Agent-to-Agent (A2A) protocol: the subset DocMind uses, following the A2A spec (v0.3,
JSON-RPC 2.0 binding).

    GET  /.well-known/agent-card.json   discovery: who the agent is, what skills it has
    POST /  "message/send"              JSON-RPC -> a completed Task
    POST /  "message/stream"            Server-Sent Events: status-update events while the
                                        agent works (one per step), then the report as an
                                        artifact-update and a final completed status

A request message carries the task twice: a text part (readable by any A2A agent) and a
data part with the typed AgentTask. The report is a data part of the Task's artifact.
Durability lives one level up, in the Temporal activity that makes the call (it retries).

Only the pieces we need are modelled; unknown fields from other A2A agents are ignored.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import uuid
from collections.abc import Awaitable, Callable
from typing import Any, Literal

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agentkit.contracts import AgentInfo, AgentReport, AgentTask
from agentkit.react import Emit

PROTOCOL_VERSION = "0.3.0"
CARD_PATH = "/.well-known/agent-card.json"

# JSON-RPC error codes (spec + A2A-specific)
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class AgentSkill(_Model):
    id: str
    name: str
    description: str
    tags: list[str] = Field(default_factory=list)


_BEARER: dict[str, list[str]] = {"bearer": []}


class AgentCard(_Model):
    name: str
    description: str
    url: str
    version: str = "0.1.0"
    protocolVersion: str = PROTOCOL_VERSION
    preferredTransport: str = "JSONRPC"
    capabilities: dict[str, Any] = Field(default_factory=lambda: {"streaming": True})
    defaultInputModes: list[str] = Field(default_factory=lambda: ["application/json"])
    defaultOutputModes: list[str] = Field(default_factory=lambda: ["application/json"])
    skills: list[AgentSkill] = Field(default_factory=list)
    securitySchemes: dict[str, Any] = Field(
        default_factory=lambda: {"bearer": {"type": "http", "scheme": "bearer"}}
    )
    security: list[dict[str, list[str]]] = Field(default_factory=lambda: [_BEARER])

    def info(self) -> AgentInfo:
        return AgentInfo(name=self.name, description=self.description, url=self.url)


class Part(_Model):
    kind: Literal["text", "data"]
    text: str | None = None
    data: dict[str, Any] | None = None


class Message(_Model):
    kind: Literal["message"] = "message"
    role: Literal["user", "agent"]
    parts: list[Part]
    messageId: str = Field(default_factory=lambda: uuid.uuid4().hex)


class Artifact(_Model):
    artifactId: str = Field(default_factory=lambda: uuid.uuid4().hex)
    name: str = "report"
    parts: list[Part]


class TaskStatus(_Model):
    state: Literal["working", "completed", "failed", "rejected"]
    message: Message | None = None


class Task(_Model):
    kind: Literal["task"] = "task"
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    contextId: str = Field(default_factory=lambda: uuid.uuid4().hex)
    status: TaskStatus
    artifacts: list[Artifact] = Field(default_factory=list)


class A2AError(RuntimeError):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(f"A2A error {code}: {message}")
        self.code = code


# The handler runs the agent; it calls `emit` with progress events ({"type": "step", ...}).
Handler = Callable[[AgentTask, Emit], Awaitable[AgentReport]]
OnEvent = Callable[[dict[str, Any]], Awaitable[None]]


def _rpc_error(req_id: Any, code: int, message: str, status: int = 200) -> JSONResponse:
    body = {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}
    return JSONResponse(body, status_code=status)


def a2a_app(card: AgentCard, handler: Handler, *, token: str) -> FastAPI:
    """A FastAPI app that serves one agent over A2A. `token` is the service bearer token."""
    app = FastAPI(title=f"{card.name} agent (A2A)", version=card.version)

    @app.get(CARD_PATH)
    async def agent_card() -> dict[str, Any]:
        return card.model_dump()

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/")
    async def rpc(request: Request) -> Response:
        auth = request.headers.get("authorization", "")
        if not hmac.compare_digest(auth, f"Bearer {token}"):
            return _rpc_error(None, INVALID_REQUEST, "unauthorized", status=401)
        try:
            body = await request.json()
        except ValueError:
            return _rpc_error(None, PARSE_ERROR, "invalid JSON")
        req_id = body.get("id")
        if body.get("jsonrpc") != "2.0" or "method" not in body:
            return _rpc_error(req_id, INVALID_REQUEST, "not a JSON-RPC 2.0 request")
        method = body["method"]
        if method not in ("message/send", "message/stream"):
            return _rpc_error(req_id, METHOD_NOT_FOUND, f"unsupported method {method}")
        try:
            message = Message.model_validate((body.get("params") or {})["message"])
            data = next(p.data for p in message.parts if p.kind == "data" and p.data)
            task = AgentTask.model_validate(data)
        except (KeyError, StopIteration, ValidationError) as exc:
            return _rpc_error(req_id, INVALID_PARAMS, f"expected an AgentTask data part: {exc}")
        if method == "message/stream":
            return StreamingResponse(_stream(handler, task, req_id), media_type="text/event-stream")
        try:
            report = await handler(task, lambda _e: None)
        except Exception as exc:
            code, text = _failure(exc)
            return _rpc_error(req_id, code, text)
        return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": _completed(report)})

    return app


def _failure(exc: Exception) -> tuple[int, str]:
    if isinstance(exc, PermissionError):  # e.g. an expired or forged scope token
        return INVALID_PARAMS, f"rejected: {exc}"
    # the caller (a Temporal activity) decides whether to retry
    return INTERNAL_ERROR, f"{type(exc).__name__}: {exc}"[:500]


def _completed(report: AgentReport) -> dict[str, Any]:
    return Task(
        status=TaskStatus(state="completed"),
        artifacts=[Artifact(parts=[Part(kind="data", data=report.model_dump(mode="json"))])],
    ).model_dump()


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, default=str)}\n\n"


async def _stream(handler: Handler, task: AgentTask, req_id: Any) -> Any:
    """Run the agent and stream its progress as A2A events."""
    task_id, context_id = uuid.uuid4().hex, uuid.uuid4().hex
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    run: asyncio.Future[AgentReport] = asyncio.ensure_future(handler(task, queue.put_nowait))

    def event(result: dict[str, Any]) -> str:
        return _sse({"jsonrpc": "2.0", "id": req_id, "result": result})

    def status(state: str, data: dict[str, Any] | None = None, final: bool = False) -> str:
        msg = Message(role="agent", parts=[Part(kind="data", data=data)]) if data else None
        return event(
            {
                "kind": "status-update",
                "taskId": task_id,
                "contextId": context_id,
                "status": TaskStatus(state=state, message=msg).model_dump(),  # type: ignore[arg-type]
                "final": final,
            }
        )

    try:
        while not (run.done() and queue.empty()):
            try:
                progress = await asyncio.wait_for(queue.get(), timeout=0.2)
            except TimeoutError:
                continue
            yield status("working", progress)
        report = run.result()
    except Exception as exc:
        code, text = _failure(exc)
        yield _sse({"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": text}})
        return
    finally:
        if not run.done():  # the caller went away
            run.cancel()
    artifact = Artifact(parts=[Part(kind="data", data=report.model_dump(mode="json"))])
    yield event(
        {
            "kind": "artifact-update",
            "taskId": task_id,
            "contextId": context_id,
            "artifact": artifact.model_dump(),
            "lastChunk": True,
        }
    )
    yield status("completed", final=True)


class A2AClient:
    """Calls one A2A agent. Pass `transport` to talk to an in-process app in tests."""

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        timeout: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}"}
        self._timeout = timeout
        self._transport = transport

    def _http(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            headers=self._headers,
            timeout=self._timeout,
            transport=self._transport,
        )

    async def card(self) -> AgentCard:
        async with self._http() as http:
            resp = await http.get(CARD_PATH)
            resp.raise_for_status()
            return AgentCard.model_validate(resp.json())

    @staticmethod
    def _request(task: AgentTask, method: str) -> dict[str, Any]:
        message = Message(
            role="user",
            parts=[
                Part(kind="text", text=task.task),
                Part(kind="data", data=task.model_dump(mode="json")),
            ],
        )
        return {
            "jsonrpc": "2.0",
            "id": uuid.uuid4().hex,
            "method": method,
            "params": {"message": message.model_dump()},
        }

    @staticmethod
    def _report(artifacts: list[Artifact]) -> AgentReport:
        for artifact in artifacts:
            for part in artifact.parts:
                if part.kind == "data" and part.data is not None:
                    return AgentReport.model_validate(part.data)
        raise A2AError(INTERNAL_ERROR, "the agent returned no report")

    async def send(self, task: AgentTask) -> AgentReport:
        """message/send: wait for the finished report."""
        async with self._http() as http:
            resp = await http.post("/", json=self._request(task, "message/send"))
        if resp.status_code == 401:
            raise A2AError(INVALID_REQUEST, "unauthorized")
        resp.raise_for_status()
        payload = resp.json()
        if "error" in payload:
            raise A2AError(payload["error"]["code"], payload["error"]["message"])
        result = Task.model_validate(payload["result"])
        if result.status.state != "completed":
            raise A2AError(INTERNAL_ERROR, f"task {result.status.state}")
        return self._report(result.artifacts)

    async def stream(self, task: AgentTask, on_event: OnEvent) -> AgentReport:
        """message/stream: hand each progress event to `on_event` as the agent works, then
        return the report."""
        artifacts: list[Artifact] = []
        async with (
            self._http() as http,
            http.stream("POST", "/", json=self._request(task, "message/stream")) as resp,
        ):
            if resp.status_code == 401:
                raise A2AError(INVALID_REQUEST, "unauthorized")
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = json.loads(line[5:])
                if "error" in payload:
                    raise A2AError(payload["error"]["code"], payload["error"]["message"])
                result = payload.get("result") or {}
                if result.get("kind") == "artifact-update":
                    artifacts.append(Artifact.model_validate(result["artifact"]))
                elif result.get("kind") == "status-update":
                    status = TaskStatus.model_validate(result["status"])
                    if status.state in ("failed", "rejected"):
                        raise A2AError(INTERNAL_ERROR, f"task {status.state}")
                    for part in status.message.parts if status.message else []:
                        if part.kind == "data" and part.data:
                            await on_event(part.data)
        return self._report(artifacts)
