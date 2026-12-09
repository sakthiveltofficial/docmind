"""Cache keys. Every answer-level key includes tenant, index version and ACL fingerprint.

* tenant        -> tenant A can never read tenant B's cached answer
* index_version -> bumped after every ingestion/ACL change, so stale answers are simply
                   never hit again (no "find and delete" invalidation)
* acl_fp        -> an admin's cached answer is never served to a viewer
"""

from __future__ import annotations

import re

from rag_core.services.ids import sha256_hex

_WS = re.compile(r"\s+")
_TRAILING_PUNCT = re.compile(r"[\s?.!]+$")


def normalize_query(q: str) -> str:
    q = _WS.sub(" ", q.strip().lower())
    return _TRAILING_PUNCT.sub("", q)


def answer_key(
    *,
    tenant_id: str,
    index_version: int,
    acl_fp: str,
    llm_model: str,
    prompt_version: str,
    query: str,
) -> str:
    qh = sha256_hex(normalize_query(query))[:32]
    return f"ans:{tenant_id}:v{index_version}:{acl_fp}:{llm_model}:{prompt_version}:{qh}"


def query_embedding_key(model_id: str, query: str) -> str:
    return f"qemb:{sha256_hex(model_id)[:12]}:{sha256_hex(normalize_query(query))[:32]}"


def chunk_embedding_key(model_id: str, text: str) -> str:
    # Exact text (not normalised): embeddings depend on exact content.
    return f"cemb:{sha256_hex(model_id)[:12]}:{sha256_hex(text)}"
