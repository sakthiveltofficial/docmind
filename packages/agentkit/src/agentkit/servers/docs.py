"""Docs MCP server: the document tools (search_documents, read_file, list_files).

Every call must carry a scope token signed by query-api (see agentkit.scope) in the MCP
request's `_meta`. The server searches only inside that scope (tenant, ACL principals and the
chat's files), so tools cannot reach another user's documents whatever the model asks for.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mcp.server.fastmcp import Context, FastMCP
from rag_core.domain.models import RetrievedChunk
from rag_core.services.agent_protocol import match_file
from rag_core.services.retrieval import RetrievalService

from agentkit.mcp_tools import SCOPE_META_KEY
from agentkit.scope import ScopeError, SignedScope, verify_scope


@dataclass
class DocsBackend:
    retrieval: RetrievalService
    collection: str
    scope_secret: str
    search_top_k: int = 6
    read_window: int = 6


def _scope(ctx: Context, secret: str) -> SignedScope:
    meta = ctx.request_context.meta
    token = (meta.model_dump() if meta else {}).get(SCOPE_META_KEY)
    if not token:
        raise ScopeError("missing scope token")
    return verify_scope(str(token), secret)


def _passages(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
    return [c.model_dump(mode="json") for c in chunks]


def _names(files: dict[str, str], limit: int = 30) -> str:
    return ", ".join(sorted(files.values())[:limit])


def docs_server(backend: DocsBackend, **fastmcp_options: Any) -> FastMCP:
    mcp = FastMCP(
        "docmind-docs",
        instructions="Search and read the user's documents in this chat.",
        **fastmcp_options,
    )

    @mcp.tool(
        description="Hybrid semantic + keyword search over the files in this chat, reranked. "
        "Returns passages with ids like S3 and a relevance score (0-1). Use specific terms; "
        "search again with other words if results are weak or only partly cover the task."
    )
    async def search_documents(query: str, ctx: Context) -> dict[str, Any]:
        signed = _scope(ctx, backend.scope_secret)
        query = query.strip()[:500]
        if not query:
            return {"error": "Give a non-empty query."}
        res = await backend.retrieval.retrieve(
            query, signed.scope, backend.collection, mode="rerank"
        )
        return {"passages": _passages(res.reranked[: backend.search_top_k])}

    @mcp.tool(
        description="Read one file in order, a few passages at a time. Use it for whole-file "
        "tasks (summarise, review, 'who is this') or to see the context around a search hit."
    )
    async def read_file(file: str, ctx: Context, start: int = 1) -> dict[str, Any]:
        signed = _scope(ctx, backend.scope_secret)
        doc_id = match_file(file, signed.files)
        if doc_id is None:
            return {"error": f"No such file in this chat. Files: {_names(signed.files)}"}
        start = max(1, int(start or 1))
        chunks = await backend.retrieval.read(signed.scope, backend.collection, 1000, doc_id=doc_id)
        window = chunks[start - 1 : start - 1 + backend.read_window]
        end = start - 1 + len(window)
        tail = f"read_file with start={end + 1} for more" if end < len(chunks) else "end of file"
        return {
            "file": signed.files[doc_id],
            "passages": _passages(window),
            "note": f"passages {start}-{end} of {len(chunks)}; {tail}",
        }

    @mcp.tool(description="List the files in this chat.")
    async def list_files(ctx: Context) -> dict[str, Any]:
        signed = _scope(ctx, backend.scope_secret)
        return {"files": sorted(signed.files.values())[:200]}

    return mcp
