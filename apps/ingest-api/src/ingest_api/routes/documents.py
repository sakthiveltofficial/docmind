"""Document lifecycle: request upload -> (browser PUTs to storage) -> complete -> async pipeline.

A document is always attached somewhere: to a chat, to a project, or to both (a file dropped
into a chat that lives inside a project). Only its owner can see or use it.

Every write that must trigger the pipeline goes through the transactional outbox: the
document row change and its event commit together or not at all.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from rag_adapters.db import repo
from rag_adapters.db.models import Document
from rag_adapters.parsing import SUPPORTED_TYPES, resolve_content_type
from rag_core.domain import DocStatus, DocumentEvent, Topics
from rag_core.domain.models import Principal
from rag_core.services.authz import attachment_acl, can_read, owner_token
from rag_core.services.ids import original_key
from rag_observability import get_logger, inject_headers
from sse_starlette.sse import EventSourceResponse

from ingest_api.state import AppState, get_principal, get_state

router = APIRouter(prefix="/documents", tags=["documents"])
log = get_logger(__name__)


class CreateDocumentIn(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content_type: str = Field(default="", max_length=160)
    size_bytes: int = Field(gt=0)
    # Where it goes: a chat (inherits the chat's project, if any) or a project directly.
    conversation_id: str | None = Field(default=None, max_length=36)
    project_id: str | None = Field(default=None, max_length=36)
    # SHA-256 of the file, computed by the browser. Only a hint to skip re-uploading a file
    # that is already here; the parser recomputes the hash from the stored bytes.
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


def _view(
    doc: Document, chat_title: str | None = None, project_name: str | None = None
) -> dict[str, Any]:
    return {**doc.to_dict(), "chat_title": chat_title, "project_name": project_name}


async def _enqueue(s: Any, topic: str, doc: Document) -> None:
    event = DocumentEvent(type=topic, tenant_id=doc.tenant_id, doc_id=doc.id, version=doc.version)
    await repo.add_outbox(
        s, topic=topic, key=doc.id, payload=event.model_dump(mode="json"), headers=inject_headers()
    )


async def _owned(s: Any, doc_id: str, p: Principal, for_update: bool = False) -> Document:
    doc = await repo.get_document(s, doc_id, for_update=for_update)
    if doc is None or doc.owner_id != p.user_id or doc.status == DocStatus.DELETING.value:
        raise HTTPException(404, "document not found")  # 404, not 403: don't leak existence
    return doc


@router.post("", status_code=201)
async def create_document(
    body: CreateDocumentIn,
    response: Response,
    p: Principal = Depends(get_principal),
    st: AppState = Depends(get_state),
) -> dict[str, Any]:
    if not body.conversation_id and not body.project_id:
        raise HTTPException(422, "attach the file to a chat or a project")
    max_bytes = st.settings.max_upload_mb * 1024 * 1024
    if body.size_bytes > max_bytes:
        raise HTTPException(413, f"file exceeds {st.settings.max_upload_mb} MB")
    content_type = resolve_content_type(body.content_type, body.filename)
    if content_type is None:
        raise HTTPException(415, f"supported types: {', '.join(SUPPORTED_TYPES.values())}")

    doc_id = str(uuid.uuid4())
    async with st.db.tenant_session(p.tenant_id) as s:
        await repo.ensure_tenant(s, p.tenant_id)
        conversation_id, project_id = None, body.project_id
        chat_title = project_name = None
        if body.conversation_id:
            conv = await repo.get_conversation(s, body.conversation_id, p.user_id)
            if conv is None:
                raise HTTPException(404, "chat not found")
            conversation_id, chat_title = conv.id, conv.title
            # A file dropped into a project chat is also a project file.
            project_id = conv.project_id or project_id
            if body.project_id and conv.project_id != body.project_id:
                raise HTTPException(422, "that chat is not in this project")
        if project_id:
            project = await repo.get_project(s, project_id, p.user_id)
            if project is None:
                raise HTTPException(404, "project not found")
            project_name = project.name
            await repo.touch_project(s, project_id)
        acl = attachment_acl(
            owner_id=p.user_id, conversation_id=conversation_id, project_id=project_id
        )
        if body.sha256:
            existing = await repo.find_duplicate(
                s,
                sha256=body.sha256,
                owner_id=p.user_id,
                conversation_id=conversation_id,
                project_id=project_id,
            )
            if existing is not None:
                # Same file already in this chat/project: nothing to upload or store again.
                log.info("upload_deduplicated", doc_id=existing.id)
                response.status_code = 200
                return {"document": _view(existing, chat_title, project_name), "duplicate": True}
        doc = await repo.create_document(
            s,
            id=doc_id,
            tenant_id=p.tenant_id,
            owner_id=p.user_id,
            filename=body.filename,
            content_type=content_type,
            size_bytes=body.size_bytes,
            blob_key=original_key(p.tenant_id, doc_id, body.filename),
            status=DocStatus.PENDING_UPLOAD.value,
            visibility="private",
            grants=[],
            conversation_id=conversation_id,
            project_id=project_id,
            acl=acl,
        )
    log.info("upload_requested", doc_id=doc.id, size=body.size_bytes, in_project=bool(project_id))
    return {
        "document": _view(doc, chat_title, project_name),
        "upload": {
            "url": st.blob.presign_put(doc.blob_key, content_type),
            "method": "PUT",
            "headers": {"Content-Type": content_type},
            "expires_in": 900,
        },
    }


@router.post("/{doc_id}/complete")
async def complete_upload(
    doc_id: str, p: Principal = Depends(get_principal), st: AppState = Depends(get_state)
) -> dict[str, Any]:
    async with st.db.tenant_session(p.tenant_id) as s:
        doc = await _owned(s, doc_id, p, for_update=True)
        if doc.status != DocStatus.PENDING_UPLOAD.value:
            return _view(doc)  # idempotent: completing twice is harmless
        size = await st.blob.head(doc.blob_key)
        if size is None:
            raise HTTPException(409, "file has not been uploaded yet")
        if size > st.settings.max_upload_mb * 1024 * 1024:
            await repo.set_status(s, doc.id, DocStatus.FAILED, error="file too large")
            raise HTTPException(413, "file too large")
        await repo.set_status(s, doc.id, DocStatus.QUEUED, size_bytes=size)
        await _enqueue(s, Topics.DOC_UPLOADED, doc)
        doc.status = DocStatus.QUEUED.value
    return _view(doc)


@router.get("")
async def list_documents(
    conversation_id: str | None = Query(default=None, max_length=36),
    project_id: str | None = Query(default=None, max_length=36),
    p: Principal = Depends(get_principal),
    st: AppState = Depends(get_state),
) -> dict[str, Any]:
    """All of the user's documents with where each is used; optionally one chat or project."""
    async with st.db.tenant_session(p.tenant_id) as s:
        rows = await repo.list_owned_documents(
            s, p.user_id, conversation_id=conversation_id, project_id=project_id
        )
    return {"documents": [_view(d, t, n) for d, t, n in rows]}


@router.get("/events")
async def document_events(
    request: Request, p: Principal = Depends(get_principal), st: AppState = Depends(get_state)
) -> EventSourceResponse:
    """Live ingestion status (SSE), only for the user's own documents."""
    mine = frozenset({owner_token(p.user_id)})

    async def stream():  # type: ignore[no-untyped-def]
        yield {"event": "ready", "data": "{}"}
        async for evt in st.redis.subscribe_status(p.tenant_id):
            if await request.is_disconnected():
                break
            acl = evt.pop("acl", [])
            if can_read(mine, acl):
                yield {"event": "status", "data": json.dumps(evt)}

    return EventSourceResponse(stream(), ping=15)


@router.get("/{doc_id}")
async def get_document(
    doc_id: str, p: Principal = Depends(get_principal), st: AppState = Depends(get_state)
) -> dict[str, Any]:
    async with st.db.tenant_session(p.tenant_id) as s:
        return _view(await _owned(s, doc_id, p))


@router.get("/{doc_id}/download")
async def download_url(
    doc_id: str,
    page: int | None = Query(default=None, ge=1),
    p: Principal = Depends(get_principal),
    st: AppState = Depends(get_state),
) -> dict[str, str]:
    """Citations open the source through here: ownership re-checked, then a 5-minute URL."""
    async with st.db.tenant_session(p.tenant_id) as s:
        doc = await _owned(s, doc_id, p)
    url = st.blob.presign_get(doc.blob_key, doc.filename, expires=300)
    return {"url": f"{url}#page={page}" if page else url, "filename": doc.filename}


@router.delete("/{doc_id}", status_code=202)
async def delete_document(
    doc_id: str, p: Principal = Depends(get_principal), st: AppState = Depends(get_state)
) -> dict[str, str]:
    async with st.db.tenant_session(p.tenant_id) as s:
        doc = await _owned(s, doc_id, p, for_update=True)
        await repo.set_status(s, doc.id, DocStatus.DELETING)
        await _enqueue(s, Topics.DOC_DELETED, doc)
    return {"status": "deleting"}
