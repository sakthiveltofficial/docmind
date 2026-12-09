"""MCP -> ReAct tools. An agent does not implement its tools; it discovers them from an MCP
server (list_tools) and calls them (call_tool). The same agent therefore works against a
remote MCP server over streamable HTTP or an in-process one in tests.

The signed access scope travels in the MCP request's `_meta`, never in the arguments: the
model neither sees it nor can change it.

Tool results are JSON. A result with "passages" (a list of RetrievedChunk) is numbered into
the agent's notebook (S1, S2, ...) so the model can cite them in finish(evidence=[...]).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from rag_core.domain.models import RetrievedChunk

from agentkit.react import Tool, ToolResult, TurnContext

SCOPE_META_KEY = "docmind/scope_token"

# How each known tool shows up in the UI: live status stage, and the step's action name.
_STAGES = {
    "search_documents": ("searching", "search"),
    "read_file": ("reading", "read"),
    "web_search": ("web", "web_search"),
}


@asynccontextmanager
async def connect_http(url: str, token: str) -> AsyncIterator[ClientSession]:
    """An MCP client session to a streamable-HTTP server, authenticated as a service."""
    headers = {"Authorization": f"Bearer {token}"}
    async with (
        streamablehttp_client(url, headers=headers) as (read, write, _),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        yield session


async def mcp_tools(session: ClientSession, scope_token: str) -> list[Tool]:
    """Every tool the server offers, as ReAct tools bound to this turn's scope."""
    listed = await session.list_tools()
    return [
        _bind(session, t.name, t.description or "", t.inputSchema, scope_token)
        for t in listed.tools
    ]


def _bind(
    session: ClientSession, name: str, description: str, schema: dict[str, Any], scope_token: str
) -> Tool:
    stage, action = _STAGES.get(name, ("working", name))

    async def run(args: dict[str, Any], ctx: TurnContext) -> ToolResult:
        detail = str(next(iter(args.values()), ""))[:120] if args else ""
        ctx.emit({"type": "status", "stage": stage, "detail": detail})
        result = await session.call_tool(name, args, meta={SCOPE_META_KEY: scope_token})
        text = "".join(getattr(c, "text", "") for c in result.content)
        if result.isError:
            return ToolResult(f"Tool error: {text[:500]}")
        try:
            data = json.loads(text)
        except ValueError:
            return ToolResult(text)
        if not isinstance(data, dict) or "passages" not in data:
            return ToolResult(json.dumps(data, ensure_ascii=False)[:4000])
        chunks = [RetrievedChunk.model_validate(p) for p in data["passages"]]
        if name == "web_search":  # show the URL next to the title for the model
            chunks = [c.model_copy(update={"filename": f"{c.filename} <{c.url}>"}) for c in chunks]
        body = ctx.notes.render(chunks, read=name == "read_file", scores=name != "read_file")
        if data.get("note"):
            body = f"{body}\n\n({data['note']})"
        record = {
            "action": action,
            "input": detail if name != "read_file" else data.get("file", detail),
            "found": len(chunks),
        }
        return ToolResult(body, record)

    return Tool(name=name, description=description, parameters=_clean(schema), run=run)


def _clean(schema: dict[str, Any]) -> dict[str, Any]:
    """MCP input schemas are JSON Schema; function calling wants a plain object schema."""
    out = {"type": "object", "properties": schema.get("properties") or {}}
    if schema.get("required"):
        out["required"] = schema["required"]
    return out
