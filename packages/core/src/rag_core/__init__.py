"""rag_core: domain models, ports and pure business logic.

Rule of this package: it never imports an infrastructure client (Qdrant, Kafka,
Postgres, Redis, S3, LLM SDKs). Everything infrastructure-shaped is a Protocol in
`rag_core.ports` and is implemented in `rag_adapters`.
"""
