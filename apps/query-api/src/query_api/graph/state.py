from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from rag_core.domain.models import AccessScope, Citation, RetrievedChunk
from rag_core.ports import LLMUsage


class ChatState(TypedDict, total=False):
    # inputs
    question: str
    history: list[dict[str, str]]
    summary: str  # short-term memory: rolling summary of compacted turns
    profile: str  # user instructions + long-term memories (rendered)
    profile_fp: str  # fingerprint of `profile`, part of the answer-cache key
    memory_enabled: bool  # long-term memory is on for this user (general answers say so)
    tenant_id: str
    scope: AccessScope
    acl_fp: str
    index_version: int
    # working state
    flags: list[str]
    blocked_reason: str | None
    cached: dict[str, Any] | None
    query_vector: list[float] | None
    search_query: str
    chunks: list[RetrievedChunk]
    candidates: int
    acl_dropped: int
    decompose: bool  # grade asks for a decomposition retry
    decomposed: bool  # it has run (at most once per turn)
    sub_queries: list[str]
    injection_flags: list[str]
    # agent
    scope_files: dict[str, str]  # doc_id -> filename for every ready file in scope
    workspace: str  # rendered facts about this chat/project and its files (see routes/chat.py)
    agent: str
    agent_steps: list[dict[str, Any]]  # tool trail: action, input, passages found
    agent_usage: LLMUsage | None
    mode: str  # "documents" (cited answer from evidence) | "general" (direct answer)
    has_files: bool
    # outputs
    answer: str
    citations: list[Citation]
    cited: list[int]
    refusal: str | None  # "blocked" | "not_found" | None
    grounded: bool
    usage: LLMUsage | None
    timings: Annotated[dict[str, float], operator.or_]
