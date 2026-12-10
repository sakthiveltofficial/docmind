# DocMind

The RAG technique itself is deliberately simple (hybrid search plus a reranker, no GraphRAG or other fancy retrieval yet). What I spent my time on is everything around it: a distributed ingestion pipeline, a distributed multi-agent system, and a tenant-based backend, built the way I'd build them for production. Every part runs as its own service and can be scaled on its own. It happens to run on my low-RAM laptop, but nothing in the design assumes one machine.

Chat with your documents and get answers you can check. Drop a PDF, Word, Markdown or text file into a chat (or into a project, so every chat in it can use the file), ask questions, and every answer points to the exact passage it came from. If the answer isn't in your files, it says so instead of guessing.

## The big picture

```mermaid
flowchart LR
    U[Browser<br/>Next.js] -->|presigned PUT| S3[(Object storage)]
    U -->|/api/ingest| IA[ingest-api]
    U -->|/api/query · SSE| QA[query-api<br/>LangGraph]
    IA -->|row + outbox, same tx| PG[(Postgres<br/>RLS)]
    PG -->|relay| K{{Kafka}}
    K --> P[parser] --> C[chunker] --> E[embedder] --> I[indexer]
    P & C & E <--> S3
    I --> Q[(Qdrant<br/>hybrid + ACL)]
    QA -->|Temporal workflow| SUP[supervisor]
    SUP -->|A2A| RAG[rag-agent]
    SUP -->|A2A| RES[research-agent]
    RAG -->|MCP + signed scope| DOCS[mcp-docs] --> Q
    RES -->|MCP| WEB[mcp-web]
    QA -->|re-check ACL| PG
    QA --> GW[LiteLLM gateway] --> LLM[DeepSeek / Claude / GPT / Ollama]
```

```
                         ┌──────────────── browser (Next.js) ────────────────┐
                         │  own sign-in UI · SSE streams · presigned upload  │
                         └───────┬──────────────────────┬──────────────┬─────┘
                                 │ :8000                │ PUT file     │ login
                          ┌──────▼──────┐               │       ┌──────▼─────┐
                          │ nginx (API  │               │       │  Keycloak  │
                          │  gateway)   │               │       │   (OIDC)   │
                          └──┬───────┬──┘               │       └────────────┘
                 /api/ingest │       │ /api/query       │
                ┌────────────▼─┐   ┌─▼──────────────────┴─────────┐
                │  ingest-api  │   │ query-api  (LangGraph)        │
                │  FastAPI     │   │ guard→cache→supervisor ──────►│ Temporal
                └──┬─────┬─────┘   │ authorize→generate→verify     │ (agents, below)
         outbox row│     │presign  └──┬──────┬───────┬───────┬─────┘
          (same tx)│     │            │      │       │       │
            ┌──────▼─┐ ┌─▼──────────┐ │ ┌────▼───┐ ┌─▼────┐ ┌▼────────┐
            │Postgres│ │ S3 (Seaweed│ │ │ Qdrant │ │Redis │ │ LiteLLM │──► DeepSeek /
            │ + RLS  │ │ FS locally)│ │ │ hybrid │ │cache │ │ gateway │    Claude / GPT /
            └──┬─────┘ └─▲────────▲─┘ │ └──▲─────┘ └──────┘ └─────────┘    Ollama
               │ relay   │        │   │    │
          ┌────▼─────────┴────────┴───┴────┴────────────────────────────────┐
          │ Kafka (Redpanda): doc.uploaded → doc.parsed → chunks.ready →    │
          │ chunks.embedded → doc.indexed   (+ acl_changed, deleted, dlq)   │
          └──┬──────────────┬──────────────┬──────────────┬─────────────────┘
        ┌────▼───┐     ┌────▼────┐    ┌────▼─────┐   ┌────▼────┐
        │ parser │     │ chunker │    │ embedder │   │ indexer │   one image,
        │ worker │     │ worker  │    │ worker   │   │ worker  │   N replicas each
        └────────┘     └─────────┘    └──────────┘   └─────────┘
```

Below is the story of how I built it, in the order I built it, and why I picked each piece.

---

## Running it

You need Docker Desktop and a DeepSeek API key. No key? Set `LLM_PROVIDER=fake` in `.env`: answers then come from an offline model that quotes the best matching sentences, and the whole pipeline still runs.

**1. Build and run everything in Docker**

```bash
cp .env.example .env          # put DEEPSEEK_API_KEY=... in .env (it's gitignored)
docker compose up -d --build  # first run downloads images and the embedding models (~5 min)
```

**2. Or skip the build and pull the images CI published**

```bash
cp .env.example .env    # uncomment PYTHON_IMAGE and WEB_IMAGE at the bottom
docker compose pull
docker compose up -d --no-build
```

Open http://localhost:8000, sign up, then try this:

1. Drag `eval/corpus/refund-policy.md` into a new chat, watch it go through the pipeline in the right panel, and ask *"How long do customers have to request a refund?"*
2. Create a project, add `hr-compensation.md`, and start two chats in it. Both can answer *"What is the salary band for L4?"*
3. Ask the same thing back in the first chat. It refuses, because that file belongs to the project, not to that chat.

| URL | What |
|---|---|
| http://localhost:8000 | The app (nginx in front of web, `/api/ingest`, `/api/query`) |
| http://localhost:8233 | Temporal UI: every chat turn as a workflow, step by step |
| http://localhost:6333/dashboard | Qdrant |
| http://localhost:4000 | LiteLLM gateway |
| http://localhost:3001 | Langfuse (`docker compose --profile observability up -d`) |

---

## Why a monorepo

Everything lives in one repo: a Next.js frontend and a Python backend, with **uv** workspaces managing the Python packages. I went with a monorepo because the services share a lot: the domain models, the retrieval logic, the guardrails, the config. In a monorepo that's a shared package instead of copy-paste or a private package registry, and one change to a shared type updates every service in the same commit.

```
packages/core           the domain: models, ports (interfaces), retrieval, RRF, guardrails, prompts, memory
packages/adapters       the real implementations: Qdrant, Postgres, Kafka, S3, parsers, chunkers, LiteLLM
packages/agentkit       my small agent library: ReAct loop, supervisor, A2A protocol, MCP servers
packages/observability  JSON logs, OpenTelemetry, Langfuse
apps/ingest-api         upload, documents, live status over SSE
apps/query-api          the chat (LangGraph), conversations, projects, memory
apps/agents             supervisor worker, rag and research agents, MCP tool servers
apps/workers            parser, chunker, embedder, indexer, outbox relay
apps/web                Next.js 15 frontend
eval/                   golden set, retrieval / safety / RAGAS / DeepEval evals
```

`core` never imports infrastructure. If I want pgvector instead of Qdrant, or SQS instead of Kafka, I write one adapter and the domain code and its tests don't change.

---

## Step 1: the ingestion pipeline

I built this first, because retrieval can only be as good as what you put in. The pipeline is **upload → parse → chunk → embed → store**, and every stage is a separate worker connected through Kafka.

**Upload.** The browser uploads the file straight to object storage with a presigned URL, so big files never go through the API. When the upload finishes, the API writes the document row **and an outbox row in the same database transaction**. A relay then publishes the outbox row to Kafka. I used the outbox pattern because "write to the DB, then publish to Kafka" is two writes, and a crash between them loses the document silently. With the outbox, either both happen or neither does.

**Parse.** I parse PDFs (pdfplumber) and Word files into markdown that keeps the real structure: headings detected from font sizes, tables kept as markdown tables where they appear, page headers and footers dropped, page numbers kept for citations. It's a simple, structure-aware parser. I picked it because it runs in under a second per file on my machine.

For harder documents (borderless tables, multi-column pages) I also added **Docling** as an option (`CHUNK_STRATEGY=docling`). It runs a layout model and a table model on every page instead of reading the raw text stream. It's much better on messy layouts but needs PyTorch and ~670 MB of models, and took ~10 s per page on my CPU, so it's opt-in. OCR for scanned files can be switched on in Docling too (`DOCLING_OCR=true`).

**Chunk.** The default is structure-aware recursive chunking: split by the document's own headings first, then pack paragraphs up to ~384 tokens, then fall back to sentences. Every chunk keeps its heading path (`Refund Policy > Exceptions`) and page. Tables stay whole or get split by rows with the header repeated. I chose structure first because a heading is the author telling you where a topic ends; fixed-size windows cut tables and definitions in half.

Two other strategies are already in the code: semantic chunking with LlamaIndex (`CHUNK_STRATEGY=semantic`, splits where the meaning shifts, but embeds every sentence during ingestion, so it's slower) and Docling's HybridChunker.

**Embed.** I use **BAAI/bge-small-en-v1.5** (384 dimensions) through FastEmbed on CPU. I picked a small model because it runs on my laptop with no API key and no data leaving the machine. In production I'd use a bigger open-source model or a proprietary one, and the code already supports that: `EMBEDDING_PROVIDER=gateway` sends embeddings through LiteLLM to any provider. Each chunk is embedded as `filename > section` + text, so "the limit is 30 days" also knows it came from the refund policy. Chunks are sized with the embedder's own tokenizer so nothing gets cut off at its 512-token limit.

**Store.** Vectors go into **Qdrant**. I picked it because it does dense and BM25 sparse vectors in one collection and applies filters *during* the search, which matters for access control (more on that below).

**Why this scales.** Each stage is a stateless worker reading one Kafka topic and writing the next, so I can scale just the slow stage: `docker compose up -d --scale worker-embedder=3`. Events only carry pointers to S3 artifacts, never the file itself. Workers are idempotent (a replayed event overwrites instead of duplicating), retry with backoff, and send poison messages to a dead-letter queue with the reason shown in the UI.

---

## Step 2: retrieval

Retrieval is **hybrid search**: a dense (semantic) search and a **BM25** keyword search run side by side, top 40 each. Dense search misses exact terms like error codes, policy names and numbers; BM25 misses paraphrases. Together they catch both.

The two result lists are merged with **Reciprocal Rank Fusion** (k=60). I used RRF because the two searches score on completely different scales, and RRF only looks at ranks, so there's nothing to calibrate.

Then a **reranker** (cross-encoder, `ms-marco-MiniLM-L-6-v2`) re-scores the top 30 and keeps the best 8. The first-stage searches compare the question and each chunk separately; a cross-encoder reads them *together*, so it's much better at telling "mentions the topic" from "actually answers the question". It adds ~100–300 ms on CPU, and it can be switched off (`RERANKER_PROVIDER=none`). If the best reranked score is below a threshold, the system refuses instead of letting the LLM improvise.

---

## Step 3: a distributed multi-agent system

With retrieval working, I added agents. A supervisor reads the question and decides which agent should handle it; the RAG agent searches, reads files, and searches again when the evidence is thin.

Here's the catch I wanted to avoid: the usual LangGraph multi-agent demo runs every agent in one Python process, in one loop. That works on a laptop and breaks in production. One slow LLM call holds up the whole loop, a crash loses the whole conversation turn, and you can't scale one agent without scaling all of them.

So I split it up:

```
 query-api ── supervisor node ──start workflow──► Temporal ◄──poll── agent-supervisor workers (N)
     ▲             │  signed scope token            (durable           │  SupervisorTurn workflow:
     │  progress   │  (tenant, ACL, files)           history)          │  plan_step (LLM) activity
     └── events ◄──┘  query "events"                                   │  delegate (A2A) activity
                                                                       ▼
                       A2A: GET /.well-known/agent-card.json · POST / message/send (JSON-RPC)
                     ┌──────────────────────────┐            ┌──────────────────────────┐
                     │ rag-agent (N replicas)   │            │ research-agent (N)       │
                     │ ReAct loop + finish()    │            │ ReAct loop + finish()    │
                     └────────────┬─────────────┘            └────────────┬─────────────┘
                     MCP (streamable HTTP, stateless) · scope token in _meta
                     ┌────────────▼─────────────┐            ┌────────────▼─────────────┐
                     │ mcp-docs                 │            │ mcp-web                  │
                     │ search_documents         │            │ web_search (Tavily key   │
                     │ read_file · list_files   │            │ lives only here)         │
                     └────────────┬─────────────┘            └──────────────────────────┘
                          Qdrant hybrid search + rerank (same stack as before)
```

- **LangGraph** runs the chat flow in query-api: guard the input, check the cache, hand off to the agents, re-check permissions, write the answer, verify citations. Every step is checkpointed, so I can see exactly why it answered what it did.
- **Temporal** runs the supervisor. An agent turn is a chain of slow calls that can fail (LLM calls, calls to other agents). Temporal records each one as an activity and retries it, so if a worker crashes mid-turn, another worker picks the turn up from where it stopped instead of starting over. I tested this by killing the supervisor worker in the middle of an agent call; a new worker retried it and the answer still arrived. It also gives me a UI where every turn is visible step by step.
- **A2A (agent-to-agent protocol)** is how the supervisor talks to agents. Each agent is its own HTTP service that publishes an agent card listing its skills. The supervisor reads the cards, so adding an agent is one more URL in config.
- **MCP** is how agents get their tools. Agents don't implement search or web search themselves; they discover and call tools on MCP servers. Add a tool to a server and every agent using it gets it.

Right now there are two agents. The **RAG agent** does the real work. The **research agent** is deliberately thin: it does web search through **Tavily** over MCP, and only shows up when `TAVILY_API_KEY` is set. It's there to prove the pattern: a new agent is a new service with a card, not a change to the supervisor.

Everything except Temporal is stateless, so each piece scales on its own: `docker compose up -d --scale rag-agent=3 --scale agent-supervisor=2`.

Two things I cared about here:
- **Agents can't widen what they see.** query-api signs the turn's access scope (tenant, permissions, files) into a short-lived token. Agents pass it along to MCP but can't read or change it; only the docs server checks it. A prompt-injected agent can ask for anything and still only gets passages the user may read.
- **Agents find evidence; they don't write the answer.** The final answer is written by one controlled step with strict citation rules, so grounding doesn't depend on how an agent behaves.

---

## Step 4: the LLM gateway

All LLM calls go through **LiteLLM**. Services only know aliases (`deepseek-flash`, `deepseek-pro`); the gateway holds the provider keys and the routing. I use **DeepSeek Flash** and **DeepSeek Pro**, with a fallback: if Pro fails or is rate-limited, the call goes to Flash instead of failing, with 2 retries. Users can switch models per message.

I chose LiteLLM because it's open source and it means swapping or adding a model (Claude, GPT, a local Ollama model) is a config change, not a code change. In production I'd add smarter routing here (by cost, by question difficulty) and per-tenant budgets.

---

## Step 5: security and guardrails

- **Input guardrails** block direct prompt-injection attempts with pattern rules. Document text is wrapped and escaped as data, so a crafted document or filename can't inject instructions either.
- **PII masking** on answers: regex-based by default, or **Microsoft Presidio** (`PII_MASKING=presidio`) for NER-based detection. It's one setting to switch.
- **Access control happens inside the vector search.** Every chunk carries access tokens (which chat, which project, which owner), and Qdrant filters on them *during* the search. Filtering after the search leaks through counts and returns half-empty results. Postgres then re-checks every passage before it reaches the LLM, so a revoked file disappears instantly even if the index lags.
- **Tenant isolation** with Postgres row-level security on every table, and the tenant always comes from the login token, never from the request.
- **Login** is Keycloak (OIDC) behind my own sign-in pages, so the same code would work with Entra ID, Okta or Cognito.

The guardrails aren't the security boundary; the access filter is. Even a perfect jailbreak only reaches chunks that chat was already allowed to read.

### Built tenant-based from the start

What I really had in mind was a system for organisations: a company signs up, its teams share documents, and roles decide who can upload, manage and read what. So I made the backend multi-tenant from day one, because adding tenancy to a system later is much harder than starting with it:

- every table has a `tenant_id`, protected by Postgres row-level security
- every vector search filters by tenant, with tenant-partitioned indexes in Qdrant
- the tenant comes from the login token (the user's Keycloak group), never from the request
- caches, rate limits, memory and audit logs are all keyed by tenant
- roles (owner, admin, editor, viewer) already exist in Keycloak

I ran out of time to build the organisation side of the UI (inviting members, shared workspaces, role management). So the frontend is a plain user sign-up for now: each new account automatically gets its own private tenant (`ws-<random id>`) with that user as its owner. The backend doesn't know the difference, so turning this into real team workspaces is mostly frontend and provisioning work.

---

## Memory

Long chats work like Claude's: the last few turns are kept word for word and older ones are compacted into a summary when the context fills up (80% by default, or "Compact now"). Compacted turns are also embedded, so a later question can recall exact details the summary dropped. Long-term facts about the user ("works in finance", "prefers bullet points") are stored with **Mem0** (or plain Postgres), learned only from the user's own messages, never from documents, so memory can't leak a file's content after access is revoked.

---

## Step 6: evaluation

I used two eval tools for two different questions: **RAGAS** for the RAG answers (faithfulness, answer relevancy, context precision) and **DeepEval** for the agent behaviour end to end.

**The dataset:** a small golden set I wrote by hand: 5 company-policy documents (refund, travel and expenses, security, HR compensation, engineering onboarding) and 23 questions with the expected answer and source file, including unanswerable ones.

**What's measured on every PR (no API key needed):**

| Eval | Metrics | Result |
|---|---|---|
| Retrieval | recall@1/3/5, MRR@10, nDCG@10 for dense, sparse, hybrid and reranked | 1.0 across the board |
| Safety | cross-project leaks (a canary file), injection block rate, refusal on unanswerable questions | 0 leaks, 100% blocked, 100% refused |
| DeepEval behaviour | right fact, `[n]` citation, right file, found by the agent's own tools | 0.81 accuracy offline, 1.00 with DeepSeek |

**LLM-judged (costs tokens, so it runs on demand and nightly):** RAGAS gated at faithfulness ≥ 0.8, answer relevancy ≥ 0.7, context precision ≥ 0.7, and DeepEval's faithfulness, relevancy, contextual precision and a citation-discipline rubric. With DeepSeek all judged DeepEval metrics passed their thresholds on 10 questions.

**What the evals made me fix along the way:**
- Chunks were sized with a GPT tokenizer, but the embedder counts differently. Up to **265 tokens per document were silently cut off** before embedding. After sizing with the embedder's own tokenizer: **0**.
- Tiny chunks (a cover-page label, a lone heading) matched everything. Merging them into the next section took them **from 7 to 1** on my test files.
- The safety eval caught **2 injection phrasings** my first patterns missed, and a `>` in a source title that could break out of the source block. Both are fixed and now pinned by tests.

To be honest about the numbers: 23 questions is small, which is why retrieval saturates at 1.0. It proves the harness and the gates work, not that retrieval is perfect. The next step is a few hundred questions from real (and thumbs-down) traffic.

---

## Step 7: tracing

Every chat turn is traced in **Langfuse**: each graph step as a span, the LLM call with its prompt, tokens and cost, and the user's thumbs up/down as a score. I picked Langfuse because it's open source and self-hostable, so traces (which contain document text) don't have to leave your infrastructure, and it's built for LLM traces specifically. Infrastructure tracing is OpenTelemetry, and the trace id travels through Kafka headers so one trace follows a document from upload through every worker.

---

## Docker Compose, and why not Kubernetes (yet)

Everything is containerised. There are two images: **one Python image** for all backend services (each service is the same image with a different command) and one for the web app. Compose runs them alongside Postgres, Redis, Redpanda (Kafka), SeaweedFS (S3), Qdrant, Keycloak, LiteLLM and Temporal, with nginx in front.

I used Compose because a reviewer can run the whole system with one command. Every service is already a stateless container with health checks, so moving to Kubernetes is packaging work, not a redesign. For real traffic I'd go to Kubernetes, below.

---

## Productionization on a hyperscaler

Every box in the compose file maps to a managed service. AWS shown; GCP and Azure in brackets.

| Local | Production |
|---|---|
| nginx | ALB + WAF / API Gateway (Cloud Load Balancing + Cloud Armor; Front Door) |
| containers | EKS (GKE; AKS). A deployment per service, **KEDA** scaling the workers on Kafka consumer lag, HPA on CPU/RPS for the APIs |
| Redpanda | MSK (Confluent / Pub/Sub; Event Hubs Kafka) |
| Postgres | Aurora PostgreSQL with RDS Proxy (Cloud SQL / AlloyDB; Azure Database for PostgreSQL) |
| SeaweedFS | S3 with lifecycle rules and KMS (GCS; Blob Storage) |
| Qdrant | Qdrant Cloud or a self-hosted StatefulSet, replicated and sharded by tenant |
| Redis | ElastiCache (Memorystore; Azure Cache for Redis) |
| Keycloak | Cognito or the customer's IdP via OIDC (Identity Platform; Entra ID) |
| LiteLLM | LiteLLM on EKS in front of Bedrock / DeepSeek / OpenAI (Vertex AI; Azure OpenAI) |
| Temporal (dev server) | Temporal Cloud or a Temporal cluster via Helm |
| embedder worker | GPU node pool (g5 / L4) or SageMaker / Bedrock embeddings |
| Langfuse + OTel | Langfuse Cloud or self-hosted; OTel Collector → X-Ray / Datadog / Grafana |

On top of that: Terraform per environment, Helm charts promoted with Argo CD, canary rollouts that roll back on error rate or an eval regression, and secrets from Secrets Manager. For millions of documents: Qdrant sharded per tenant with quantised vectors, GPU embedding with batching, and re-indexing into a new collection behind an alias.

---

## Tests and CI/CD

- **~110 unit tests** that need no Docker or network, including the whole distributed chain in one process (supervisor → A2A → RAG agent → MCP → retrieval) and the full chat graph with fakes.
- **Integration tests** against real Postgres (row-level security), Qdrant (the access filter) and Temporal (a full agent turn), using testcontainers.
- **End-to-end tests** against the running stack: upload → cited answer, project sharing, and another user not being able to see your files.

GitHub Actions:

| Workflow | What it does |
|---|---|
| `ci.yml` | Lint (ruff), types (mypy), unit and integration tests, web type-check and build, on every PR |
| `release.yml` | Builds both Docker images on every PR; on merge to `main` pushes them to **GitHub Container Registry** (`ghcr.io/sakthiveltofficial/docmind-python` and `-web`) |
| `eval.yml` | Retrieval, safety and DeepEval checks when prompts, retrieval or chunking change, failing on regression |
| `nightly.yml` | Full stack, e2e tests and the full RAGAS run (when LLM evals are enabled) |

---

## How I used AI

I built this with **Claude Code**, across **2 sessions**. I did the design: which pieces to use, how access control should work at retrieval time, the shape of the pipeline and the agents. Claude Code wrote most of the code under that direction, and I reviewed and ran all of it. It was a real productivity multiplier, but I didn't trust it blindly: every library integration (Qdrant, LangGraph, Temporal, Langfuse) was checked against the installed versions, and several bugs above were caught by tests and evals, not by reading the code.

---

## What I'd improve next

- **Finish the organisation side:** invite members into a tenant, shared workspaces and projects, role management in the UI. The backend already supports it.
- **Keep improving retrieval,** and try **GraphRAG** for questions that span many documents ("which policies mention contractors?"), where chunk search alone struggles.
- **A bigger eval set** (~300 questions from real usage, including thumbs-down answers) and real RAGAS trend tracking per release.
- **Better parsing for messy files:** use Docling only for PDFs that need it (tables, columns, scans), on a GPU worker pool.
- **Parent-document retrieval:** match on small chunks, give the LLM the whole section. Section paths are already on every chunk.
- **A real injection classifier** (Llama Guard / Prompt Guard) instead of pattern rules, and Presidio by default.
- **More agents and smarter routing:** a cheap model for agent steps, a stronger one for the final answer.
- **Kubernetes:** Helm charts, KEDA on consumer lag, Terraform, and eval-gated canary rollouts.

Known limitations today: no OCR unless you turn on Docling's; the default parser can mix up multi-column PDFs; agent answers take 8–20 s with DeepSeek (more on a memory-starved laptop); the local Kafka, Qdrant and Postgres are single-node; and Temporal runs as its dev server locally.

More detail on the big decisions is in [`docs/adr`](docs/adr).
