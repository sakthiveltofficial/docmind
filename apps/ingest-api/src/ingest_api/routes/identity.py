from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from rag_core.domain.models import Principal

from ingest_api.state import get_principal

router = APIRouter(tags=["identity"])


@router.get("/me")
async def me(p: Principal = Depends(get_principal)) -> dict[str, Any]:
    return {"user_id": p.user_id, "email": p.email, "name": p.name}
