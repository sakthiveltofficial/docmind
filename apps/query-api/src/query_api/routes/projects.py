"""Projects: a shared set of documents that every chat inside the project can use."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from rag_adapters.db import repo
from rag_core.domain.models import Principal

from query_api.routes.chat import enqueue_deletes
from query_api.state import AppState, get_principal, get_state

router = APIRouter(prefix="/projects", tags=["projects"])


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)


class ProjectPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=2000)


@router.get("")
async def list_projects(
    p: Principal = Depends(get_principal), st: AppState = Depends(get_state)
) -> dict[str, Any]:
    async with st.db.tenant_session(p.tenant_id) as s:
        rows = await repo.list_projects(s, p.user_id)
    return {"projects": [{**pr.to_dict(), "chats": c, "files": f} for pr, c, f in rows]}


@router.post("", status_code=201)
async def create_project(
    body: ProjectIn, p: Principal = Depends(get_principal), st: AppState = Depends(get_state)
) -> dict[str, Any]:
    async with st.db.tenant_session(p.tenant_id) as s:
        await repo.ensure_tenant(s, p.tenant_id)
        pr = await repo.create_project(s, p, body.name.strip(), body.description.strip())
        return {**pr.to_dict(), "chats": 0, "files": 0}


@router.get("/{project_id}")
async def get_project(
    project_id: str, p: Principal = Depends(get_principal), st: AppState = Depends(get_state)
) -> dict[str, Any]:
    async with st.db.tenant_session(p.tenant_id) as s:
        pr = await repo.get_project(s, project_id, p.user_id)
        if pr is None:
            raise HTTPException(404, "project not found")
        return pr.to_dict()


@router.patch("/{project_id}")
async def patch_project(
    project_id: str,
    body: ProjectPatch,
    p: Principal = Depends(get_principal),
    st: AppState = Depends(get_state),
) -> dict[str, Any]:
    async with st.db.tenant_session(p.tenant_id) as s:
        pr = await repo.get_project(s, project_id, p.user_id)
        if pr is None:
            raise HTTPException(404, "project not found")
        for key, value in body.model_dump(exclude_none=True).items():
            setattr(pr, key, value.strip())
        await s.flush()
        return pr.to_dict()


@router.delete("/{project_id}", status_code=204)
async def delete_project(
    project_id: str, p: Principal = Depends(get_principal), st: AppState = Depends(get_state)
) -> None:
    """Deletes the project, its chats, and all of its files."""
    async with st.db.tenant_session(p.tenant_id) as s:
        try:
            docs = await repo.delete_project(s, project_id, p.user_id)
        except LookupError:
            raise HTTPException(404, "project not found") from None
        await enqueue_deletes(s, docs)
