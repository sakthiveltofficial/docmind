"""Web MCP server: web_search through Tavily.

It registers no tools when no Tavily key is configured, and the research agent then reports
no skills, so the supervisor is never offered it. The key lives only in this service.

Privacy: a web query leaves the system. The research agent's prompt forbids putting content
from the user's files into a query.
"""

from __future__ import annotations

import hashlib
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP
from rag_core.domain.models import RetrievedChunk

TAVILY_URL = "https://api.tavily.com/search"


async def tavily_search(api_key: str, query: str, max_results: int) -> list[dict[str, Any]]:
    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.post(
            TAVILY_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json={"query": query, "max_results": max_results, "search_depth": "basic"},
        )
        resp.raise_for_status()
        return list(resp.json().get("results") or [])


def web_chunk(r: dict[str, Any]) -> RetrievedChunk | None:
    url = str(r.get("url") or "")
    text = str(r.get("content") or "").strip()
    if not url.startswith(("http://", "https://")) or not text:
        return None
    return RetrievedChunk(
        point_id="web-" + hashlib.sha256(url.encode()).hexdigest()[:24],
        doc_id=f"web:{url}",
        text=text,
        filename=str(r.get("title") or url)[:200],
        score=float(r.get("score") or 0.0),
        url=url,
        kind="web",
    )


def web_server(api_key: str | None, max_results: int = 5, **fastmcp_options: Any) -> FastMCP:
    mcp = FastMCP("docmind-web", instructions="Search the public web.", **fastmcp_options)
    if not api_key:
        return mcp

    @mcp.tool(
        description="Search the public web. Returns results with ids like S7, a title, URL and "
        "extract. Never include content from the user's files in the query."
    )
    async def web_search(query: str) -> dict[str, Any]:
        query = query.strip()[:400]
        if not query:
            return {"error": "Give a non-empty query."}
        try:
            results = await tavily_search(api_key, query, max_results)
        except httpx.HTTPError as exc:
            return {"error": f"Web search failed ({type(exc).__name__}); try another query."}
        chunks = [c for c in (web_chunk(r) for r in results) if c is not None]
        return {"passages": [c.model_dump(mode="json") for c in chunks]}

    return mcp
