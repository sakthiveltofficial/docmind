"""Per-user personalisation: custom instructions, long-term memory, auto-compact threshold."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from rag_adapters.db import repo
from rag_core.domain.models import Principal

from query_api.memory import min_compact_threshold
from query_api.memory_store import DuplicateOrUnsafe
from query_api.state import AppState, get_principal, get_state

router = APIRouter(tags=["profile"])


class SettingsIn(BaseModel):
    instructions: str | None = Field(default=None, max_length=4000)
    memory_enabled: bool | None = None
    # null/0 = automatic (a share of the model's context window)
    auto_compact_tokens: int | None = Field(default=None, ge=0, le=1_000_000)


class MemoryIn(BaseModel):
    content: str = Field(min_length=3, max_length=200)


def _settings_view(st: AppState, row: Any) -> dict[str, Any]:
    s = st.settings
    options = [int(x) for x in s.auto_compact_options.split(",") if x.strip().isdigit()]
    return {
        "instructions": row.instructions or "",
        "memory_enabled": bool(row.memory_enabled) and s.memory_enabled,
        "memory_available": s.memory_enabled,
        "auto_compact_tokens": row.auto_compact_tokens or None,
        "auto_compact_options": [
            o for o in options if min_compact_threshold(s) <= o < s.llm_context_window
        ],
        "context_window": s.llm_context_window,
        "auto_threshold": int(s.llm_context_window * s.auto_compact_ratio),
    }


@router.get("/settings")
async def get_settings(
    p: Principal = Depends(get_principal), st: AppState = Depends(get_state)
) -> dict[str, Any]:
    async with st.db.tenant_session(p.tenant_id) as s:
        row = await repo.get_user_settings(s, p.tenant_id, p.user_id)
    return _settings_view(st, row)


@router.put("/settings")
async def put_settings(
    body: SettingsIn, p: Principal = Depends(get_principal), st: AppState = Depends(get_state)
) -> dict[str, Any]:
    fields = body.model_dump(exclude_unset=True)
    if "instructions" in fields and fields["instructions"] is not None:
        fields["instructions"] = fields["instructions"].strip()[
            : st.settings.instructions_max_chars
        ]
    if "auto_compact_tokens" in fields and not fields["auto_compact_tokens"]:
        fields["auto_compact_tokens"] = None
    fields = {k: v for k, v in fields.items() if v is not None or k == "auto_compact_tokens"}
    async with st.db.tenant_session(p.tenant_id) as s:
        await repo.ensure_tenant(s, p.tenant_id)
        row = await repo.save_user_settings(s, p.tenant_id, p.user_id, **fields)
        await repo.add_audit(
            s,
            tenant_id=p.tenant_id,
            user_id=p.user_id,
            action="settings.update",
            meta={"fields": sorted(fields)},
        )
        return _settings_view(st, row)


@router.get("/memories")
async def list_memories(
    p: Principal = Depends(get_principal), st: AppState = Depends(get_state)
) -> dict[str, Any]:
    rows = await st.memory.list(p, st.settings.memory_max_items)
    return {
        "memories": rows,
        "max_items": st.settings.memory_max_items,
        "backend": st.settings.memory_backend,
    }


@router.post("/memories", status_code=201)
async def add_memory(
    body: MemoryIn, p: Principal = Depends(get_principal), st: AppState = Depends(get_state)
) -> dict[str, Any]:
    try:
        return dict(await st.memory.add(p, body.content))
    except DuplicateOrUnsafe:
        raise HTTPException(
            422, "memory is a duplicate or looks like personal data / a secret"
        ) from None


@router.delete("/memories/{memory_id}", status_code=204)
async def delete_memory(
    memory_id: str, p: Principal = Depends(get_principal), st: AppState = Depends(get_state)
) -> None:
    if not await st.memory.delete(p, memory_id):
        raise HTTPException(404, "memory not found")


@router.delete("/memories")
async def clear_memories(
    p: Principal = Depends(get_principal), st: AppState = Depends(get_state)
) -> dict[str, int]:
    deleted = await st.memory.clear(p)
    async with st.db.tenant_session(p.tenant_id) as s:
        await repo.add_audit(
            s,
            tenant_id=p.tenant_id,
            user_id=p.user_id,
            action="memory.clear",
            meta={"deleted": deleted},
        )
    return {"deleted": deleted}


def _json_escape(text: str) -> str:
    import json

    return json.dumps(text)[1:-1]
