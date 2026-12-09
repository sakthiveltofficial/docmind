"""Deterministic identities. These are what make the pipeline idempotent.

Kafka delivers at-least-once, so every stage may run twice. Because a chunk's vector-store
id is derived from (doc_id, version, index), a retry overwrites the same point instead of
creating a duplicate.
"""

from __future__ import annotations

import hashlib
import re
import uuid

_NAMESPACE = uuid.UUID("6f1c2f0e-6a52-4d8e-9a8f-1f3b8c7d2e10")


def chunk_point_id(doc_id: str, version: int, index: int) -> str:
    return str(uuid.uuid5(_NAMESPACE, f"{doc_id}:{version}:{index}"))


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()


def collection_name(embedding_model: str, dim: int) -> str:
    """One collection per embedding model: vectors from different models are incomparable.

    'BAAI/bge-small-en-v1.5', 384 -> 'chunks__baai_bge_small_en_v1_5__384'
    """
    slug = re.sub(r"[^a-z0-9]+", "_", embedding_model.lower()).strip("_")
    return f"chunks__{slug}__{dim}"


def artifact_key(tenant_id: str, doc_id: str, version: int, stage: str) -> str:
    return f"{tenant_id}/{doc_id}/v{version}/{stage}.json"


def original_key(tenant_id: str, doc_id: str, filename: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", filename)[:120] or "file"
    return f"{tenant_id}/{doc_id}/original/{safe}"
