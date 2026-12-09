"""Single source of configuration, read from environment variables (12-factor)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

    # ------------------------------------------------------------------ service
    app_env: Literal["local", "test", "ci", "prod"] = "local"
    service_name: str = "rag"
    log_level: str = "INFO"

    # ------------------------------------------------------------------ postgres
    # The app connects as a NON-superuser role so Row-Level Security is enforced.
    database_url: str = "postgresql+asyncpg://app_user:app_password@localhost:5432/ragdb"
    # Migrations run as the table owner.
    database_admin_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/ragdb"
    db_pool_size: int = 10

    # ------------------------------------------------------------------ redis
    redis_url: str = "redis://localhost:6379/0"

    # ------------------------------------------------------------------ kafka
    kafka_bootstrap: str = "localhost:19092"
    kafka_topic_partitions: int = 6
    worker_max_attempts: int = 4
    worker_backoff_base_seconds: float = 1.0

    # ------------------------------------------------------------------ object storage
    s3_endpoint: str = "http://localhost:9000"
    # Endpoint the *browser* can reach; presigned URLs are signed against it.
    s3_public_endpoint: str = "http://localhost:9000"
    # Origins allowed to PUT/GET presigned URLs from the browser (the web app's address).
    s3_cors_origins: str = "http://localhost:3000,http://localhost:8000"
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin"  # noqa: S105 - local default only
    s3_bucket: str = "documents"
    s3_region: str = "us-east-1"
    max_upload_mb: int = 50

    # ------------------------------------------------------------------ vector store
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    hnsw_ef: int = 128

    # ------------------------------------------------------------------ models
    # Embedding model + vector store are chosen ONCE at setup: changing the
    # embedding model invalidates every stored vector, so it requires a re-index
    # (POST /admin/reindex). The LLM is swappable at runtime via the gateway.
    embedding_provider: Literal["fastembed", "gateway"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int | None = None  # required for gateway models; auto for fastembed
    embedding_batch_size: int = 64
    sparse_model: str = "Qdrant/bm25"
    reranker_provider: Literal["fastembed", "gateway", "none"] = "fastembed"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    model_cache_dir: str = "./.models"

    llm_provider: Literal["gateway", "fake"] = "gateway"
    # Default model alias (as named in infra/litellm/config.yaml) + the allowlist users can
    # switch between from the UI. Aliases, not provider ids: the gateway maps them.
    llm_model: str = "deepseek-flash"
    llm_models: str = "deepseek-flash,deepseek-pro"
    llm_gateway_url: str = "http://localhost:4000"
    llm_gateway_key: str = "sk-local-master-key"
    llm_max_tokens: int = 1024
    llm_timeout_seconds: float = 60.0

    # ------------------------------------------------------------------ chunking
    chunk_strategy: Literal["recursive", "semantic", "docling"] = "recursive"
    # "recursive" = structure-aware (headings -> sections -> size-bounded chunks)
    # "docling"   = Docling layout model to parse + its HybridChunker (optional dependency
    #               group `docling`; the parser worker needs it too)
    docling_ocr: bool = False  # OCR for scanned PDFs (Docling only; another model, slower)
    chunk_size_tokens: int = 384  # target, counted with the embedding model's tokenizer
    chunk_overlap_tokens: int = 48  # sentence overlap inside a section
    chunk_min_tokens: int = 64  # smaller sections are merged into the next one
    embed_max_tokens: int = 512  # embedder input limit: chunk + contextual header must fit

    # ------------------------------------------------------------------ retrieval
    top_k_dense: int = 40
    top_k_sparse: int = 40
    rrf_k: int = 60
    rerank_candidates: int = 30
    rerank_top_n: int = 8
    # Below this reranker score we refuse instead of guessing ("not in documents").
    min_relevance_score: float = 0.05
    # Multi-part questions ("X, and also Y?") score low against every chunk with a cross-encoder,
    # so they hit the refusal threshold. On a miss, split the question into sub-questions, retrieve
    # each, merge and grade again. Costs one extra LLM call, and only on the refusal path.
    decompose_on_miss: bool = True
    decompose_min_words: int = 6
    max_subqueries: int = 3
    context_token_budget: int = 6000
    history_turns: int = 6

    # ------------------------------------------------------------------ agents
    # A supervisor delegates each turn to ReAct agents (query_api/agents): the RAG agent decides
    # what to search, judges the results and retrieves more until it has enough; a writer answers.
    supervisor_max_steps: int = 4  # delegation rounds per turn
    supervisor_max_delegations: int = 3
    agent_max_steps: int = 6  # tool-calling rounds per agent run
    agent_max_tool_calls: int = 8  # total tool calls per agent run (calls can be parallel)
    research_max_tool_calls: int = 4  # web searches per research run
    agent_step_max_tokens: int = 800
    agent_search_top_k: int = 6  # passages returned per search
    agent_read_window: int = 6  # passages returned per read_file
    evidence_token_budget: int = 12000  # passages handed to the writer
    # Research agent: web search via Tavily. Off unless TAVILY_API_KEY is set (in .env only).
    tavily_api_key: str | None = None
    web_search_max_results: int = 5

    # ------------------------------------------------------------------ distributed agents
    # "inprocess": the supervisor and agents run inside query-api (tests, single-node demo).
    # "temporal": query-api starts a durable Temporal workflow; the supervisor runs on agent
    # workers and delegates over A2A to agent services, whose tools come from MCP servers.
    agent_runtime: Literal["inprocess", "temporal"] = "inprocess"
    temporal_address: str = "localhost:7233"
    temporal_namespace: str = "default"
    temporal_task_queue: str = "docmind-agents"
    # A2A agent services the supervisor may delegate to (comma-separated base URLs).
    a2a_agent_urls: str = "http://localhost:8010,http://localhost:8011"
    mcp_docs_url: str = "http://localhost:8020/mcp"
    mcp_web_url: str = "http://localhost:8021/mcp"
    # Service-to-service bearer token for A2A and MCP calls (internal network only).
    agent_service_token: str = "docmind-local-agent-token"  # noqa: S105 (dev default)
    # Signs the user's access scope for MCP tools. Only query-api and the docs MCP server
    # hold it, so an agent (which handles untrusted model output) cannot widen its scope.
    agent_scope_secret: str = "docmind-local-scope-secret"  # noqa: S105 (dev default)
    agent_scope_ttl_seconds: int = 300

    # ------------------------------------------------------------------ memory + compaction
    # Short-term memory = recent turns + a rolling summary of older turns (compaction).
    # Long-term memory  = durable facts about the USER (never about documents), across chats.
    llm_context_window: int = 64_000  # tokens the model accepts (DeepSeek: 128k; kept conservative)
    llm_output_reserve: int = 2_000  # tokens kept free for the answer
    auto_compact_ratio: float = 0.8  # compact when history fills this share of its budget
    auto_compact_options: str = (
        "12000,16000,24000,32000"  # extra thresholds users can pick in the UI
    )
    compact_keep_recent_turns: int = 3  # turns kept verbatim after compaction
    # Recall: compacted turns are also indexed, and each later question pulls back the most
    # relevant ones word for word (the summary keeps the gist, recall keeps the details).
    recall_enabled: bool = True
    recall_top_k: int = 3
    recall_min_score: float = 0.55
    recall_token_budget: int = 1200
    memory_enabled: bool = True
    memory_max_items: int = 50
    memory_token_budget: int = 800
    # Long-term memory store: "postgres" (built in) or "mem0" (Mem0 on Qdrant, using the LLM
    # gateway for fact extraction and the local embedding model).
    memory_backend: Literal["postgres", "mem0"] = "postgres"
    mem0_collection: str = "docmind_memories"
    # LangGraph checkpoints: every node's state of every turn, keyed by conversation.
    # "postgres" in deployments, "memory" for tests, "none" to switch them off.
    graph_checkpointer: Literal["none", "memory", "postgres"] = "memory"
    instructions_max_chars: int = 4000

    # ------------------------------------------------------------------ caching
    answer_cache_ttl_seconds: int = 3600
    embedding_cache_ttl_seconds: int = 60 * 60 * 24 * 30
    semantic_cache_enabled: bool = True
    semantic_cache_threshold: float = 0.95

    # ------------------------------------------------------------------ limits / guardrails
    rate_limit_tenant_per_minute: int = 300
    rate_limit_user_per_minute: int = 30
    max_question_chars: int = 2000
    pii_masking: Literal["none", "regex", "presidio"] = "regex"

    # ------------------------------------------------------------------ auth (OIDC)
    oidc_issuer: str = "http://localhost:8080/realms/chatdocs"
    oidc_jwks_url: str = "http://localhost:8080/realms/chatdocs/protocol/openid-connect/certs"
    oidc_audience: str = "chat-api"

    # ------------------------------------------------------------------ observability
    otel_exporter_otlp_endpoint: str | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "http://localhost:3001"

    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:8000"])

    @property
    def llm_model_list(self) -> list[str]:
        models = [m.strip() for m in self.llm_models.split(",") if m.strip()]
        return models if self.llm_model in models else [self.llm_model, *models]


@lru_cache
def get_settings() -> Settings:
    return Settings()
