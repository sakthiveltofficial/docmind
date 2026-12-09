# ADR 0003: Fixed embedding model, runtime-swappable LLM behind a gateway

**Status:** accepted

## Context
The LLM landscape changes monthly; embeddings define the vector space of the whole index.

## Decision
The embedding model and vector store are chosen at setup (switchable in config, applied via a
blue-green re-index into a new collection named after the model). LLMs are called by alias
through LiteLLM; users can switch between allow-listed aliases per message.

## Consequences
+ Provider keys, retries and fallbacks live in one place; services are provider-agnostic.
+ Model changes never silently corrupt the index.
- Changing the embedding model costs a full re-index (deliberate and visible).
