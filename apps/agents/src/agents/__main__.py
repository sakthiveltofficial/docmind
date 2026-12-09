"""Entry point for every agent-side service (one image, one command per role):

    python -m agents supervisor       Temporal worker running the SupervisorTurn workflow
    python -m agents rag-agent        A2A agent service            (default :8010)
    python -m agents research-agent   A2A agent service            (default :8011)
    python -m agents mcp-docs         MCP server: document tools   (default :8020)
    python -m agents mcp-web          MCP server: web search       (default :8021)

Options: --host (default 0.0.0.0), --port, --public-url (the URL other services reach an
agent at; advertised in its agent card).
"""

from __future__ import annotations

import argparse
import asyncio
from typing import Any

import uvicorn

PORTS = {"rag-agent": 8010, "research-agent": 8011, "mcp-docs": 8020, "mcp-web": 8021}


def main() -> None:
    parser = argparse.ArgumentParser(prog="agents")
    parser.add_argument("role", choices=["supervisor", *PORTS])
    parser.add_argument("--host", default="0.0.0.0")  # noqa: S104 (container default)
    parser.add_argument("--port", type=int)
    parser.add_argument("--public-url")
    args = parser.parse_args()

    if args.role == "supervisor":
        from agents.supervisor.worker import run_worker

        asyncio.run(run_worker())
        return

    asyncio.run(serve(args.role, args.host, args.port, args.public_url))


async def serve(role: str, host: str, port: int | None, public_url: str | None) -> None:
    """Build the app and serve it in one event loop (its clients are bound to that loop)."""
    from agents.config import settings_for

    s = settings_for(role)
    port = port or PORTS[role]
    public_url = public_url or f"http://localhost:{port}"
    app: Any
    if role in ("rag-agent", "research-agent"):
        from agentkit.agents import RAG, RESEARCH

        from agents.a2a_service import agent_app

        spec, mcp_url = (RAG, s.mcp_docs_url) if role == "rag-agent" else (RESEARCH, s.mcp_web_url)
        app = agent_app(spec, public_url=public_url, mcp_url=mcp_url, s=s)
    elif role == "mcp-docs":
        from agents.mcp_servers import docs_app

        app = await docs_app(s)
    else:
        from agents.mcp_servers import web_app

        app = web_app(s)
    await uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning")).serve()


if __name__ == "__main__":
    main()
