# ADR 0002: Permission-aware retrieval by ACL pre-filtering

**Status:** accepted

## Context
Users must only get answers from documents they can read. Filtering after top-k retrieval
leaks (result counts, empty pages) and degrades recall for users with narrow access.

## Decision
Denormalise an ACL token list onto every chunk (user:, group:, role:, tenant:) and pass the
user's principals as a filter INSIDE the vector search (Qdrant filtered HNSW). Re-check the
final chunks against Postgres (the source of truth) before generation. ACL changes are
metadata-only payload updates. Tenant isolation additionally uses Postgres RLS.

## Consequences
+ top-k is top-k of what the user may see; revocation is effective immediately via the re-check.
+ Sharing changes don't require re-embedding.
- ACL is duplicated in two stores; drift is detected (post-retrieval drops are logged/alerted).
