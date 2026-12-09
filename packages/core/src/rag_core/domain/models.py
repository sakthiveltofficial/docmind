"""Domain models shared by every service."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from pydantic import BaseModel, Field


class Role(StrEnum):
    OWNER = "owner"
    ADMIN = "admin"
    EDITOR = "editor"
    VIEWER = "viewer"


class Visibility(StrEnum):
    PRIVATE = "private"  # owner (+ tenant admins) only
    SHARED = "shared"  # owner + explicit users / groups
    TENANT = "tenant"  # everyone in the tenant


class DocStatus(StrEnum):
    PENDING_UPLOAD = "pending_upload"
    QUEUED = "queued"
    PARSING = "parsing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    READY = "ready"
    FAILED = "failed"
    DUPLICATE = "duplicate"
    DELETING = "deleting"

    @property
    def is_terminal(self) -> bool:
        return self in {DocStatus.READY, DocStatus.FAILED, DocStatus.DUPLICATE}


@dataclass(frozen=True, slots=True)
class Principal:
    """The authenticated caller. Built ONLY from a verified JWT, never from the request body."""

    user_id: str
    tenant_id: str
    email: str = ""
    name: str = ""
    roles: frozenset[Role] = field(default_factory=frozenset)
    groups: tuple[str, ...] = ()  # group paths, e.g. "/acme/finance"

    def has_role(self, *roles: Role) -> bool:
        return bool(self.roles.intersection(roles))


@dataclass(frozen=True, slots=True)
class AccessScope:
    """What a search is allowed to see. Every VectorStore search REQUIRES one.

    `principals` are ACL tokens such as "user:42", "group:/acme/finance", "role:admin",
    "tenant:acme". A chunk is visible when its ACL shares at least one token.
    """

    tenant_id: str
    principals: frozenset[str]

    def __post_init__(self) -> None:
        if not self.tenant_id:
            raise ValueError("AccessScope requires a tenant_id")
        if not self.principals:
            raise ValueError("AccessScope requires at least one principal (fail closed)")


class SparseVec(BaseModel):
    indices: list[int]
    values: list[float]


class ParsedPage(BaseModel):
    page: int | None = None  # 1-based page for paginated formats, None otherwise
    text: str


class ChunkDraft(BaseModel):
    """Output of the chunker, before ids/embeddings are attached."""

    text: str
    page: int | None = None
    section: str | None = None
    token_count: int = 0


class StoredChunk(BaseModel):
    """A chunk with its stable identity; the unit that flows chunker -> embedder -> indexer."""

    point_id: str
    doc_id: str
    tenant_id: str
    version: int
    index: int
    text: str
    embed_text: str  # text actually embedded (contextual header + text)
    page: int | None = None
    section: str | None = None
    token_count: int = 0


class EmbeddedChunk(StoredChunk):
    dense: list[float]
    sparse: SparseVec


class IndexedPoint(BaseModel):
    point_id: str
    dense: list[float]
    sparse: SparseVec
    payload: dict[str, object]


class RetrievedChunk(BaseModel):
    point_id: str
    doc_id: str
    text: str
    filename: str = ""
    page: int | None = None
    section: str | None = None
    score: float = 0.0  # meaning depends on stage: similarity, RRF score or rerank score
    acl: list[str] = Field(default_factory=list)
    chunk_index: int | None = None  # position in its document (reading order)
    url: str | None = None  # set for web results; doc_id is then "web:<url>"
    kind: str = "file"  # "file" (user's index, ACL re-checked) | "web" | "workspace"


class Citation(BaseModel):
    index: int  # the [n] marker used in the answer
    doc_id: str
    filename: str
    page: int | None = None
    section: str | None = None
    point_id: str
    snippet: str
    score: float = 0.0
    url: str | None = None  # web results (research agent); None for the user's files
    kind: str = "file"  # "file" | "web" | "workspace" (facts about this chat/project)
