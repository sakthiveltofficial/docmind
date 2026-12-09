"""Serve the MCP tool servers over streamable HTTP.

    python -m agents mcp-docs   :8020/mcp   search_documents, read_file, list_files
    python -m agents mcp-web    :8021/mcp   web_search (only with TAVILY_API_KEY)

Stateless HTTP with JSON responses: any replica can serve any call, so the servers scale
behind a plain load balancer with no session affinity. Callers authenticate with the service
token; user-level access is enforced per call by the signed scope token.
"""

from __future__ import annotations

import hmac
from typing import Any

from agentkit.servers.docs import DocsBackend, docs_server
from agentkit.servers.web import web_server
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from rag_core.config import Settings

from agents.config import build_retrieval

# Service-to-service on an internal network: callers are authenticated by token, so the
# browser-oriented DNS-rebinding Host check is not needed (it would reject Docker hostnames).
HTTP_OPTIONS: dict[str, Any] = {
    "stateless_http": True,
    "json_response": True,
    "transport_security": TransportSecuritySettings(enable_dns_rebinding_protection=False),
}


class ServiceAuth:
    """ASGI middleware: every HTTP request except /healthz needs the service bearer token."""

    def __init__(self, app: Any, token: str) -> None:
        self.app = app
        self.expected = f"Bearer {token}".encode()

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            if scope["path"] == "/healthz":
                await _respond(send, 200, b'{"status":"ok"}')
                return
            auth = dict(scope["headers"]).get(b"authorization", b"")
            if not hmac.compare_digest(auth, self.expected):
                await _respond(send, 401, b'{"error":"unauthorized"}')
                return
        await self.app(scope, receive, send)


async def _respond(send: Any, status: int, body: bytes) -> None:
    headers = [(b"content-type", b"application/json")]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


def http_app(server: FastMCP, token: str) -> Any:
    return ServiceAuth(server.streamable_http_app(), token)


async def docs_app(s: Settings) -> Any:
    retrieval = await build_retrieval(s)
    backend = DocsBackend(
        retrieval=retrieval.service,
        collection=retrieval.collection,
        scope_secret=s.agent_scope_secret,
        search_top_k=s.agent_search_top_k,
        read_window=s.agent_read_window,
    )
    return http_app(docs_server(backend, **HTTP_OPTIONS), s.agent_service_token)


def web_app(s: Settings) -> Any:
    server = web_server(s.tavily_api_key, s.web_search_max_results, **HTTP_OPTIONS)
    return http_app(server, s.agent_service_token)
