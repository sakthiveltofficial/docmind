# DocMind

**Chat with your documents, and trust every answer.**

DocMind works like the file features in ChatGPT and Claude: drop a PDF, Word file, Markdown or text into a chat and ask about it, or create a **project** whose files every chat inside it can use. Every answer cites the passages it came from, and a chat only ever reads the files it is allowed to. Questions that don't need the files (a greeting, "explain TCP vs UDP", "remember my name") get a normal, clearly labelled general answer.

I treated this as a production system that happens to run on one laptop, not as a notebook demo. Ingestion is an event-driven pipeline of independently scalable workers. Parsing is layout-aware and chunking follows the document's own structure. Retrieval is hybrid with reranking. Which files a chat may read is enforced inside the vector search, not after it. The LLM sits behind a gateway so models are switchable at runtime. The chat has Claude-style short-term memory (compaction plus recall) and long-term memory.

Answers are gathered by a **distributed multi-agent system**: a supervisor runs as a durable **Temporal** workflow and delegates over the **A2A** protocol to stateless agent services, which get their tools from **MCP** servers. Long-term memory runs on **Mem0**, every turn is checkpointed with **LangGraph**, and answers are evaluated with **RAGAS** and **DeepEval**.

> **Status:** runs end to end with `docker compose up`, or with only the infrastructure in Docker and the apps running locally. 99 unit tests, the integration tests (Postgres RLS, Qdrant ACL filter, Temporal), end-to-end tests through the distributed agents, a retrieval eval, a safety eval (ACL canary, prompt injection, refusal) and a DeepEval suite. See [Known limitations](#known-limitations).

---

## Start here

**The core is small, and everything else is a layer on top of it.** If you read one path through the code, read this one:

1. A file is uploaded → parsed into structured markdown → split into chunks along its headings → embedded → indexed with the chat's access token on every chunk.
2. A question is searched (dense + keyword, fused, reranked) **only among chunks the chat may read**, and the answer is written from those passages with `[n]` citations, or refused.

Everything else (agents, Temporal, A2A/MCP, memory, caching, evals) improves that path or makes it operable at scale, and each piece can be switched off:

| Layer | Switch it off with | What still works |
|---|---|---|
| Real LLM | `LLM_PROVIDER=fake` | Offline extractive answers with citations, so tests and demos need no key |
| Distributed agents | `AGENT_RUNTIME=inprocess` | The same supervisor and agents, in one process |
| Reranker | `RERANKER_PROVIDER=none` | Hybrid search + RRF |
| Long-term memory | the Memory toggle, or `MEMORY_BACKEND=postgres` | Chats, compaction, recall |
| Observability | leave out the `observability` profile | Structured logs |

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

**How to read the repo:** `packages/core` is the domain (no infrastructure imports: ports, retrieval, guardrails, prompts, memory). `packages/adapters` implements the ports (Qdrant, Postgres, Kafka, S3, parsers, chunkers). `apps/*` are the deployables, each thin. `docs/adr` records the big decisions. The sections below explain the *why* behind each piece and what I traded for it.

---

## Contents

0. [Start here](#start-here)
1. [Quick start](#quick-start)
2. [What it does](#what-it-does)
3. [Architecture](#architecture)
   - [Distributed multi-agent system](#distributed-multi-agent-system)
4. [Key decisions and trade-offs](#key-decisions-and-trade-offs)
5. [RAG / LLM design](#rag--llm-design)
6. [Security and access control](#security-and-access-control)
7. [Memory and compaction](#memory-and-compaction)
8. [Testing and evaluation](#testing-and-evaluation)
9. [Productionization on a hyperscaler](#productionization-on-a-hyperscaler)
10. [Engineering standards](#engineering-standards)
11. [How I used AI tools](#how-i-used-ai-tools)
12. [Known limitations](#known-limitations)
13. [What I would do with more time](#what-i-would-do-with-more-time)

---

## Quick start

Prerequisites: Docker Desktop (≈ 8 GB RAM for Docker), and a DeepSeek API key, or none for offline mode.

```bash
cp .env.example .env          # put DEEPSEEK_API_KEY=... in .env (gitignored)
docker compose up -d --build  # first run downloads images + embedding models (~5 min)
```

Open **http://localhost:8000**, click **Sign up** and create an account (or sign in as a seeded user such as `bob`, password `Passw0rd!`, local seed only). Then try:

1. Drag `eval/corpus/refund-policy.md` into a new chat. Watch it go through the pipeline in the right panel, then ask *"How long do customers have to request a refund?"*.
2. Open **Projects**, create one, add `hr-compensation.md`, and start two chats in it: both can answer *"What is the salary band for L4?"*.
3. Ask the same question back in the first chat: it refuses, because that file belongs to the project, not to this chat.
4. Open **Documents** to see every file and where it is used.

No API key? Set `LLM_PROVIDER=fake` in `.env`. Answers then come from an offline extractive model that quotes the best matching sentences with citations, and the whole pipeline still runs.

**Skip the build: run the published images.** Every merge to `main` publishes the app images to GitHub Container Registry (see [CI](#testing-and-evaluation)):

```bash
cp .env.example .env    # then uncomment PYTHON_IMAGE and WEB_IMAGE at the bottom
docker compose pull
docker compose up -d --no-build
```

The images are `ghcr.io/sakthiveltofficial/docmind-python` (APIs, workers, migrations) and `ghcr.io/sakthiveltofficial/docmind-web`, tagged `latest`, `sha-<commit>` and the release version. They are built for `linux/amd64`; Apple Silicon runs them under emulation.

**Low on RAM? Run only the infrastructure in Docker** and the apps natively. This is how I develop on a 16 GB laptop (Windows, PowerShell):

```powershell
docker compose up -d postgres redis redpanda objectstore qdrant keycloak litellm temporal   # infra only
uv sync --all-packages
cd apps/web; npm ci; cd ../..
.\scripts\dev-local.ps1          # migrations + topics, both APIs, 5 workers, agents, MCP servers, web on :3000
# open http://localhost:3000
.\scripts\dev-local.ps1 -Stop    # stop the apps (infra keeps running)
```

Logs go to `.dev-logs/`. The script sets every URL to the Docker-published ports, so no `.env` edits are needed beyond your API key.

Useful extras:

```bash
docker compose up -d --scale worker-embedder=3          # scale one pipeline stage
docker compose up -d --scale rag-agent=3 --scale agent-supervisor=2   # scale the agents
docker compose --profile observability up -d            # + Langfuse traces on :3001
make test        # unit tests (no Docker)     make eval   # retrieval + safety evals
```

| URL | What |
|---|---|
| http://localhost:8000 | App (nginx gateway: web, `/api/ingest`, `/api/query`) |
| http://localhost:8080 | Keycloak (admin / admin) |
| http://localhost:6333/dashboard | Qdrant |
| http://localhost:4000 | LiteLLM gateway |
| http://localhost:8233 | Temporal UI: every chat turn's `SupervisorTurn` workflow, step by step |
| http://localhost:3001 | Langfuse (with the `observability` profile) |

---

## What it does

**Files in chats and projects**
- **Attach in a chat:** drag a file anywhere onto the conversation, or use the paperclip. It appears as a chip with a progress ring (uploading, reading, chunking, embedding, indexing) and becomes *Ready*; Send waits until it is. A file attached in a normal chat is used **only by that chat**.
- **Projects:** a project has its own shared files. Every chat started inside the project can answer from all of them. A file dropped into a project chat belongs to **that chat and the project**, so the project's other chats can use it too.
- **Live pipeline view:** the right panel animates what is happening to the file (upload, queue, parse, chunk, embed, index), with real details: pages, chunk count, embedding model. Updates arrive over SSE.
- **Documents page:** every file you have added, labelled with where it is used: *Chat*, *Project*, or *Project › Chat*. Open or delete from there.
- Uploads go straight to object storage (presigned URL: files never pass through the API). Duplicates of the same file in the same chat or project are detected by content hash and not re-embedded.
- Deleting a chat deletes the files attached only to it. Deleting a project deletes its chats and files.

**Chat**
- Streaming answers with inline `[n]` citations. Clicking one opens the exact passage, page and section.
- Refuses with *"I couldn't find that in the documents you have access to"* instead of guessing.
- **Also a general assistant:** greetings, general knowledge, writing help and "remember that…" are answered directly, without sources, and labelled *General answer · not from your documents*. Anything about your documents, organisation or data still goes through retrieval, even in a chat with no files, so it is refused rather than invented.
- **Agentic answers:** a supervisor agent plans each turn and delegates to a RAG agent (and, when enabled, a web research agent). The thread shows what they did live (*searched "…", read cv.md, 2 web searches*) and keeps it, folded, on the answer.
- **Workspace-aware:** the agents always know whether this is a standalone or project chat, the project's name, and every file in scope with where it came from. "Which files does this project have?" works; asking about project files from a standalone chat gets a clear "this isn't a project chat".
- **Attach and press Enter:** sending files with no text gets a short cited overview of each file and an offer to help.
- **Checkpoints:** hover a message of yours and *Rewind* to hide it and everything after it; the text goes back into the composer. *Restore* brings the hidden turns back, until you send something new.
- **Duplicates:** attaching a file that is already in the chat or project shows a notice and reuses the existing copy; nothing is uploaded or indexed twice.
- **Every chat has a URL** (`/chat/<id>` or `/projects/<project>/chat/<id>`), so refresh, back/forward and links work.
- Model switcher (DeepSeek Flash / Pro) per message; the default and allowlist come from config.
- Claude-desktop-style three-pane layout:
  - **left:** new chat, search, projects, documents, pinned and recent chats
  - **centre:** the thread, with drag-and-drop attachments
  - **right:** the chat's (or project's) files as collapsible rows (each opens its live ingestion pipeline; rows open while a file processes and fold up when it's ready; *Collapse all / Expand all*), instructions, memory and a context meter with auto-compact
- **Project page:** title with a *…* menu (rename, description, delete), a *New chat in <project>* box that starts a chat with your first message, and *Chats* / *Sources* tabs (sources sortable by newest, oldest or name, filterable to project files or files from chats, with a drop zone).
- Thumbs up/down feedback, sent to Langfuse as a score.

**Accounts**
- Anyone can sign up on DocMind's own sign-in and sign-up pages (no Keycloak screens; see the auth decision below). Each account's files, chats and projects are private to it.
- The auth pages have their own orange theme. The left panel plays `apps/web/public/login/hero.mp4` if it exists, and otherwise shows a CSS rendition of the same light bars.

---

## Architecture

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

**Repository layout** (uv workspace monorepo, hexagonal architecture):

```
packages/core           domain models, ports (interfaces), pure services: authz, RRF,
                        retrieval, guardrails, context building, memory/compaction, prompts
packages/adapters       Qdrant, FastEmbed, LiteLLM client, S3, Kafka, Postgres (+ migrations),
                        Redis, Keycloak JWT, parsers + chunkers (built-in and Docling)
packages/observability  structlog JSON logs, OpenTelemetry, Langfuse wrapper
packages/agentkit       the agent library: ReAct loop, supervisor loop, agent definitions,
                        A2A protocol, MCP tool bridge + MCP servers, signed scope tokens
apps/ingest-api         upload into a chat or project, documents, SSE status
apps/query-api          chat graph (LangGraph + checkpoints), conversations, projects,
                        memory (Postgres or Mem0), agent runtime (in-process or Temporal)
apps/agents             agent services, one image, one command per role: Temporal supervisor
                        worker, A2A rag/research agents, MCP docs/web tool servers
apps/workers            parser / chunker / embedder / indexer / outbox relay
apps/web                Next.js 15 frontend
eval/                   corpus, golden set, retrieval + safety + RAGAS evals,
                        DeepEval suite (eval/deepeval)
infra/                  Dockerfile, nginx, Keycloak realm, LiteLLM, Postgres init
```

`rag_core` imports nothing from infrastructure. Swapping Qdrant for pgvector, or Kafka for SQS, means writing one adapter. The domain logic and its tests stay untouched.

### Ingestion flow

1. `POST /documents` creates the row and returns a presigned PUT URL. The browser uploads directly to S3.
2. `POST /documents/{id}/complete` checks that the object exists, then writes `QUEUED` **and an outbox row in the same transaction**.
3. The outbox relay publishes the row to `doc.uploaded`. A crash between the DB write and Kafka can't lose the event: this is the transactional outbox pattern.
4. Each worker consumes one topic, does one job, writes its artifact to S3 and publishes the next event:
   - **parser:** extracts text per page, dedups by SHA-256: the same file twice in the same chat or project is stored once. The browser sends the file's hash first, so a repeat isn't even uploaded. The parser re-checks under a Postgres advisory lock, so two copies uploaded seconds apart can't both be indexed. The same file in two different chats is indexed for each, since each chat may only read its own files.
   - **chunker:** structure-aware, size-bounded chunks with heading paths (see [RAG / LLM design](#rag--llm-design))
   - **embedder:** batched, Redis-cached by content hash
   - **indexer:** upserts to Qdrant, deletes the old version, marks the document READY
5. Events carry pointers, never payloads (the claim-check pattern), so a 500-page PDF doesn't become a 50 MB Kafka message.

Reliability:
- **Idempotent:** point IDs are `uuid5(doc_id, version, index)`, so a replayed event overwrites instead of duplicating.
- **Ordered per document:** documents are partitioned by `doc_id`.
- **Retries:** exponential backoff with jitter, then the DLQ with the document marked FAILED and the reason shown in the UI.
- **Version-checked:** a stale event (the document was re-uploaded or deleted meanwhile) is dropped.

### Query flow (LangGraph)

```
guard_input ─► cache_lookup ─► supervisor ─► authorize ─► generate ─► guard_output
     │              │              │             │
     ▼              ▼              ▼             ▼
 refusal(blocked)  cached answer  agents      refusal(not found)
```

The `supervisor` node signs the user's access scope and hands the turn to the agent runtime; it gets back the evidence (passages) the agents chose. `authorize` re-checks every file passage against Postgres, then the writer (`generate`) and verifier (`guard_output`) produce the cited answer. Agents gather evidence; they never write the answer, so grounding and refusal rules don't depend on agent behaviour.

Each node is a traced span: OpenTelemetry for infrastructure and Langfuse for the LLM view. Node timings are returned with every answer, and tokens stream to the browser over SSE.

### Distributed multi-agent system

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

| Piece | Protocol / tech | What it does |
|---|---|---|
| **Supervisor** | Temporal workflow `SupervisorTurn` on `agent-supervisor` workers | Reads the question, the conversation and a *workspace card* (standalone or project chat, project, every file in scope and where it came from) and decides which agent to ask and with what task. Each LLM call (`plan_step`) and each agent call (`delegate`) is an **activity**: recorded, retried with backoff, heart-beating. |
| **RAG agent** | A2A service | Searches, reads whole files for vague questions ("who is this guy?"), searches again when the evidence is thin, then finishes with the passages that answer the task. |
| **Research agent** | A2A service | Web search for questions about the outside world, or when the user asks for the web. Its queries never contain file content. It advertises no skills (and is never offered) unless `TAVILY_API_KEY` is set. |
| **Tool servers** | MCP (`mcp-docs`, `mcp-web`) | Agents don't implement tools: they discover them (`list_tools`) and call them (`call_tool`). Adding a tool means adding it to an MCP server; every agent using that server gets it. |
| **Discovery** | A2A agent cards | The supervisor reads each agent's card and only offers agents that currently have skills. Adding an agent means one more URL in `A2A_AGENT_URLS`. |

Why it scales and stays safe:
- **Everything is stateless except Temporal.** Agents keep no state between tasks: a report carries the passages themselves, not ids into a shared notebook. MCP servers run stateless HTTP with JSON responses. Any replica can serve any request behind a plain load balancer, and `--scale rag-agent=5` just works.
- **Durable turns.** A worker crash mid-turn doesn't lose the turn: another worker replays the workflow from Temporal's history, reuses every finished LLM and agent call, and retries the interrupted one. I tested this by killing the supervisor worker during an A2A call; a new worker picked the call up as attempt 2 and the turn completed.
- **Live progress.** Agents stream their steps over A2A `message/stream` (Server-Sent Events). The `delegate` activity signals each step to the turn's workflow as it arrives; query-api reads the workflow's events with a Temporal query and streams them to the browser, so you see "Searched…", "Read…" while the agent works.
- **Least privilege across services.** query-api signs the turn's access scope (tenant, ACL principals, files in the chat) as a short-lived HMAC token. Agents pass it through MCP's `_meta` without being able to read or change it. Only the docs MCP server verifies it, and it searches only inside that scope. A prompt-injected agent can ask for anything, but it only ever gets passages the user may read. Service calls (A2A, MCP) also need a service bearer token.
- **Budgets** cap cost and latency: supervisor 4 steps / 3 delegations, each agent 6 steps / 8 tool calls (research 4), 800 tokens per step, 12K tokens of evidence.
- **Guarantees that don't rely on the LLM:** if the supervisor never delegates, the RAG agent runs anyway. An agent that finishes with an explicit empty evidence list means *refuse*.

**Two runtimes, one implementation.** `AGENT_RUNTIME=temporal` (Compose and `scripts/dev-local.ps1`) runs the system above. `AGENT_RUNTIME=inprocess` (the default for tests and a single-node demo) runs the *same* supervisor loop and the *same* agents inside query-api, with in-memory MCP servers. The loop (`agentkit.supervisor.run_supervisor`) only takes two injected functions, `plan` and `delegate`; in Temporal those are activities. Offline (no API key), agents follow a deterministic tool policy, so tests run the whole thing without a model.

---

## Key decisions and trade-offs

| Decision | Why | Trade-off I accepted |
|---|---|---|
| **Event-driven pipeline on Kafka**, one worker per stage | Stages have very different costs: embedding is CPU/GPU-bound, parsing is I/O-bound. Scaling them separately and replaying from any stage beats one big Celery task. | More moving parts than a task queue. Redpanda keeps it to one container locally. |
| **Transactional outbox** instead of publishing from the API | DB write + publish is a dual write. The outbox makes it atomic without distributed transactions. | ~0.5 s relay latency; an extra table. |
| **Qdrant** | Native hybrid (dense + sparse BM25) with server-side IDF, payload indexes with `is_tenant` partitioning, int8 quantization, and filtering *during* HNSW traversal. | One more datastore than pgvector. At the scale this targets, pgvector + `tsvector` would need two queries and app-side fusion. |
| **Hybrid search + RRF + cross-encoder rerank** | Dense misses exact terms (error codes, policy names, numbers). BM25 misses paraphrases. RRF needs no score calibration. The reranker fixes ordering in the top 30. | Rerank adds ~100–300 ms on CPU. It's a config flag (`RERANKER_PROVIDER=none`). |
| **Open-source embeddings by default** (`bge-small-en-v1.5`, 384-d, FastEmbed/ONNX) | No API key, data stays local, fast on CPU, good MTEB retrieval scores for its size. | Weaker than large proprietary models on hard queries. `EMBEDDING_PROVIDER=gateway` switches to any LiteLLM embedding model. |
| **Embedding model fixed at setup; LLM swappable at runtime** | Changing the embedding model invalidates every vector. Collections are named `chunks__{model}__{dim}`, so a switch builds a new collection (every document replayed through the pipeline) while the old one serves. The LLM has no stored state, so users can switch per message. | Switching embeddings costs a re-index (deliberate). |
| **LiteLLM gateway** | Provider keys live only in the gateway. Services call aliases (`deepseek-flash`), with fallbacks (Pro → Flash), retries and spend tracking in one place. | One more hop (~5 ms). |
| **ACL pre-filtering in the vector DB** + Postgres re-check | Post-filtering the top-k leaks through counts and returns empty pages. Pre-filtering means top-k is top-k *of what you may see*. The Postgres re-check makes revocation instant even if the index lags. | ACL tokens are denormalised onto chunks. An ACL change is a metadata-only `set_payload`, not a re-embed. |
| **Postgres Row-Level Security** for tenant isolation | A missing `WHERE tenant_id` in one query can't leak another tenant. The app connects as a non-owner role with `FORCE RLS`. | Every request sets `app.tenant_id` in its transaction. |
| **Keycloak (OIDC)** instead of hand-rolled auth | Real tokens with groups and roles; the same code works with Entra ID, Okta or Cognito. | A heavier container locally. |
| **Own sign-in UI + server-side token exchange** (password grant via a confidential client) instead of Keycloak's hosted pages | The product owns its sign-in screen. The client secret stays on the Next.js server. The refresh token sits in an `httpOnly`, `SameSite=Strict` cookie scoped to `/api/auth`, so page scripts can't read it. The access token is in memory only, never in storage. Same-origin checks, a per-IP rate limit in nginx and Keycloak's lockout after 5 failures guard the form. | The password grant is deprecated in OAuth 2.1, and it rules out SSO redirects (Google, Entra) and passkeys on this screen. Moving to a hosted or redirect flow later doesn't change the APIs, which only verify JWTs. |
| **Docker Compose**, not Kubernetes, for the deliverable | One command for a reviewer, and every service is a stateless container ready for K8s. The K8s story is [below](#productionization-on-a-hyperscaler). | No autoscaling locally (`--scale` is manual). |
| **Temporal** for the agent turn | An agent turn is a chain of slow, failure-prone calls (LLM, other agents). Temporal makes each one a recorded, retried activity, so a crashed worker resumes the turn instead of losing it, and every turn is inspectable in its UI. | One more cluster to run (Temporal Cloud or Helm in production). The supervisor loop must be deterministic, so all I/O lives in activities. |
| **A2A between agents, MCP for tools** | Open protocols at the two seams: agents find and call each other by agent card + JSON-RPC (A2A); tools are discovered and called over MCP. Agents, tools and the supervisor deploy and scale independently, and third-party A2A agents or MCP servers plug in without code changes. | A hop per tool call, which is small next to LLM latency. |
| **Signed scope tokens** for agent tools | The agent is the component that reads untrusted text. It must not be able to widen what it can see, so it never holds the key: only query-api (signs) and the docs MCP server (verifies) do. | Tokens are short-lived (5 min). A turn longer than that would need a refresh. |
| **SeaweedFS** as local S3 | MinIO stopped publishing community images; SeaweedFS is Apache-2.0 and S3-compatible. The app only speaks the S3 API. | None for the app; in production this is S3/GCS/Blob. |

ADRs with more detail are in [`docs/adr`](docs/adr).

---

## RAG / LLM design

**Parsing** turns every format into the same thing, markdown with real structure, so one chunker handles them all (`packages/adapters/src/rag_adapters/parsing.py`):
- **PDF** (pdfplumber, layout-aware). Headings are detected from font size: the sizes clearly above the body text are ranked into levels, and short all-bold lines count as the lowest level. Ruled tables are emitted as markdown tables *where they appear*, and their text is removed from the running text so it isn't indexed twice. Repeated page headers, footers and page numbers are dropped. Lines are rejoined into paragraphs, and hyphenated line breaks are mended. The page number is kept for citations.
- **DOCX** is read in document order, so tables stay in place. Heading styles become headings; documents written without heading styles (common) get the same short-bold-line rule as PDFs. List items become `- `.
- Encrypted, corrupt or empty files fail permanently with a readable reason. OCR is out of scope for now.

**Chunking** follows the document's structure first and size second (`chunking.py`):
- Sections follow the heading tree **across pages**, and every chunk keeps its heading path (`Refund Policy > Exceptions`) and the page it starts on.
- Inside a section, paragraphs and tables are packed to ~384 tokens, **counted with the embedding model's own tokenizer**. A chunk plus its contextual header always fits the model's 512-token input. (Before I measured this, up to 265 tokens per document were silently cut off before embedding.)
- Long paragraphs split at sentence boundaries, with a one or two sentence overlap that never crosses a section.
- Tables are kept whole when they fit. A longer table is split by rows, and every part repeats the header row.
- Tiny sections (a cover-page label, a one-line heading) are merged into the next section, with their heading kept in the text, instead of becoming near-empty chunks that match everything.
- **Contextual chunk headers:** the embedded text is `filename > section` + chunk. "The limit is 30 days" is far more findable when its vector also knows it's from the refund policy. The stored and displayed text stays clean.
- The upload card reports how a file was actually split (*"64 chunks from 55 sections"*, or *"no headings found: split by paragraph"*).
- A semantic chunker is available via `CHUNK_STRATEGY=semantic`; it is not the default because it embeds every sentence during ingestion.

Why structure-first: a heading is the author telling you where one topic ends. Fixed-size windows cut tables and definitions in half; pure semantic splitting is expensive and still ignores the headings. Measured on real proposal, invoice and report files, this gave 0 truncated tokens (from 265), 1 tiny chunk (from 7) and every table intact.

**Docling backend (optional, `CHUNK_STRATEGY=docling`).** The built-in PDF parser reads the character stream, so it can't *see* layout: borderless tables and multi-column pages come out as lines. Docling runs a layout model and a table-structure model (TableFormer) on every page and returns a typed document tree, and its `HybridChunker` chunks along that tree. I kept both behind the same two ports, because the right choice depends on the documents:

| | Built-in (default) | Docling |
|---|---|---|
| How it finds structure | font sizes, bold lines, ruling lines | layout model + TableFormer |
| Borderless tables, multi-column pages | lines of text | tables and reading order recovered |
| Speed (my 16-page proposal, CPU) | under 1 s | ~157 s (~10 s/page on a 16 GB laptop under memory pressure) |
| Footprint | pure Python | PyTorch (CPU build) + ~670 MB of models |

How it fits the pipeline without changing it:
- The parser and chunker are separate workers, so the parser stores Docling's document tree in the parsed artifact in S3, next to the usual per-page markdown. The chunker uses the tree when it is there (`DocumentChunker`), and the page chunker when it isn't (plain text, or files parsed before the switch).
- The `HybridChunker` counts tokens with our embedder's tokenizer and leaves room for the `filename > section` header, so nothing is truncated. Tables are serialized as markdown (split by rows with the header repeated), the same as the built-in path, and tiny chunks are folded into the next one with their heading kept.
- On my proposal PDF: 39 chunks from 32 sections, 0 over the embedder's limit, 24 chunks carrying tables.
- It is an **opt-in dependency group**: `uv sync --all-packages --group docling`, then `uv run python -m workers warmup` downloads the models once into `.models/docling`. For images: `UV_SYNC_ARGS="--group docling" docker compose build`. PyTorch is pinned to the CPU-only index, so a Linux image doesn't pull several GB of CUDA libraries. CI and the default image stay light.
- Switching an existing deployment re-parses only new uploads; re-ingest a file to re-chunk it.

**Retrieval:**
- Dense (HNSW, cosine, int8-quantized with rescoring) and sparse (BM25 with IDF) searches run in parallel, top 40 each, with the tenant and ACL filter inside the search.
- RRF fusion (k=60), then a cross-encoder rerank (`ms-marco-MiniLM-L-6`) of the top 30, keeping the top 8.
- Below a minimum relevance score, the system **refuses** rather than letting the LLM improvise.
- **Multi-part questions** ("hotel limits, and do I need MFA?") are handled by the RAG agent itself: it issues one search per part and keeps searching until each part has evidence, instead of relying on one query scoring well against every passage.

**Generation:**
- A token-budgeted context (6k tokens) with numbered `<source>` blocks.
- The system prompt says to use only the sources, cite every claim, refuse with an exact sentence, and treat source text as data, not instructions.
- Output guard: invalid citation numbers are stripped, and an answer with no valid citation is marked *unverified* in the UI.

**Caching**, in three layers:
1. Embeddings, keyed by content hash.
2. Exact answers, keyed by tenant, index version, ACL fingerprint, model, prompt version, user-profile fingerprint and normalised question.
3. A semantic answer cache (cosine ≥ 0.95) scoped by the same fields.

Uploading a document bumps the tenant's index version, which invalidates answers instantly; there's no TTL guessing. Two users with different permissions never share a cached answer.

**Prompts are versioned code** (`PROMPT_VERSION`). A prompt change triggers the eval workflow, and the version is part of the cache key.

---

## Security and access control

Today the model is deliberately simple: **every file belongs to one user, and only that user can see or use it.** Think of it as row-level access per user. On top of that, each file records *where* it is used, as ACL tokens on the document and on every one of its chunks:

```
attached in a chat           → owner:<user>, chat:<chat>
added to a project           → owner:<user>, project:<project>
attached in a project chat   → owner:<user>, chat:<chat>, project:<project>
```

A conversation retrieves with exactly **one** token: its project's token if it lives in a project (so every project file is shared by all of the project's chats), otherwise its own chat token (so a file attached in one chat never surfaces in another). The server derives that token from a conversation it has verified the user owns; the browser never sends it. The match happens *inside* Qdrant.

### Scaling up: tenants and role-based access

Tenancy is already enforced underneath, invisibly: each account gets its own private tenant (Postgres RLS on every table, a tenant filter on every vector search, the tenant taken from the token). That is the seam for growing this into team workspaces:

- **Tenants** become organisations with many members instead of one person.
- **Role-based access** (owner, admin, editor, viewer) decides what each member may do: upload, manage others' files, see usage and the audit log.
- **Sharing** adds `user:` and `group:` tokens to a file's ACL, the same mechanism the chat and project tokens use. Re-sharing is a metadata update on the chunks, not a re-embed.

An earlier version of this repo had exactly that (Keycloak groups as tenants, four roles, per-document sharing and an admin dashboard). I took it out of the product to keep the experience simple for a single user; the retrieval, caching and audit layers did not need to change, because they only ever see ACL tokens.

Defence in depth:

1. **Tenant isolation** (one tenant per account today):
   - the `tenant_id` filter on every Qdrant query, with tenant-partitioned indexes
   - Postgres RLS on every table
   - the tenant comes from the JWT, never from the request body
2. **ACL pre-filter** in the vector search: a chat or project token, never a token the client chose.
3. **Post-retrieval re-check** against Postgres, the source of truth. Any drop is logged as an index-drift alert.
4. **Fail closed:** an empty principal set raises, and an empty ACL is refused by the store.
5. **Cache keys include an ACL fingerprint**, so two chats never share a cached answer (two chats in the same project may, since they read the same files).
6. **Memory never stores document content**, so it can't become a side channel around revocation.
7. **Audit log** (append-only: the app role has no UPDATE or DELETE) records each question's hash and the document IDs whose text was sent to the model.

Prompt injection:
- Direct attacks are blocked at the input by a regex guard; the eval caught two phrasings my first pattern set missed.
- Indirect injection (instructions hidden in documents) is detected and traced.
- Sources are wrapped as data, and the `<source>` attribute and body are escaped so a crafted filename or document can't close its block and forge prompt structure. The eval found this one too.
- PII masking (regex, or Presidio optional) runs on answers.

The key point: **the guard is not the security boundary, the ACL is.** Even a perfect jailbreak only reaches chunks this chat is already allowed to read.

---

## Memory and compaction

Modelled on how Claude handles long conversations. The right panel shows it live.

| Kind | Where | Backend |
|---|---|---|
| Short-term (this conversation) | last turns + rolling summary, in Postgres | built in (below) |
| Long-term (about the user) | durable facts, in every prompt | **Mem0** (`MEMORY_BACKEND=mem0`) or Postgres (default) |
| Turn state | the graph state after every node of every turn | **LangGraph checkpoints** (`GRAPH_CHECKPOINTER=postgres`/`memory`) |

- **Short-term memory** = the last turns verbatim + a rolling **summary** of older turns. Every turn's prompt is budgeted:

  `system + instructions + memories + summary + recent turns + sources budget + answer reserve ≤ context window`

- **Auto-compaction:**
  - When the total crosses the threshold (80% of the window by default, or 8K / 16K / 32K picked in the UI), older turns are summarised by the LLM. Only the last 3 turns stay verbatim.
  - The thread shows *"N earlier messages compacted into a summary"* and can expand it.
  - "Compact now" does it manually.
  - Raw messages are never deleted: the UI and audit trail keep everything, and only the *prompt* uses the summary.
  - If summarisation fails, a deterministic fallback summary is used, so compaction can never fail a turn.
- **Recall (summary + search):**
  - A summary keeps the gist but drops details ("the second name you suggested").
  - So each compacted turn (user message + answer) is also embedded into a Qdrant collection (`recall__…`), filtered by tenant, user and conversation.
  - Every later question searches it. The top matches (score ≥ 0.55, at most 3, within 1,200 tokens) go into the prompt **verbatim**, next to the summary.
  - The trail shows *"Recalled N earlier messages"*. Deleting the chat deletes its recall points.
  - Chats compacted before recall existed are indexed the first time they need it.
- **Long-term memory**, behind one `MemoryStore` interface (`apps/query-api/src/query_api/memory_store.py`):
  - After each answer, a background task learns durable facts *about the user* ("works in finance", "prefers bullet points") **from the user's own message only**, never from document text, so a memory can't carry a document's content past an ACL revocation.
  - **Mem0:** extraction and the add / update / delete decision per fact are Mem0's, stored in Qdrant (collection `docmind_memories`), embedded by the same local model as the documents, with the LLM going through the LiteLLM gateway. Personal data is masked *before* Mem0 sees the message, and memories are namespaced per tenant and user, so one user can never list or delete another's.
  - **Postgres** (default): the same flow with our own extraction prompt, deduplication, and rejection of anything that looks like an email, phone number or key. At most 50 are kept, evicting auto memories before manual ones.
  - Users can view, add, delete, clear or switch memory off; the UI is the same for both backends.
- **LangGraph checkpoints:** the graph runs with a checkpointer, `thread_id` = the turn's message id, so the state after every node (flags, agent steps, evidence, what `authorize` dropped, the answer) is stored. `GET /conversations/{id}/messages/{message_id}/checkpoints` returns them, for debugging and audits ("why did it answer this?"). Postgres in deployments; in memory for tests and on Windows (psycopg's async driver can't use Windows' default event loop).
- **General assistant:** not every message needs the files.
  - The supervisor can call `answer_directly` for greetings, general knowledge, writing or coding help, "remember that…" and questions about the user themselves.
  - The writer then answers without sources, and the UI labels it *"General answer · not from your documents"*.
  - It is told never to state facts about the user's documents, organisation or data. Those questions still go to retrieval, and are refused when the files don't cover them, even in a chat with no files.
  - General answers are never cached, because they can be personal.
- **Instructions:** per-user custom instructions. They're injected as *personalisation*, explicitly subordinate to the grounding and citation rules. The answer-cache key includes a profile fingerprint, so personalised answers are never served to someone else.
- **Context meter:** a token breakdown (system, instructions, memory, summary, messages, reserved sources and answer, free) for the active chat, from `GET /context`.

---

## Testing and evaluation

| Layer | What | Where |
|---|---|---|
| Unit (99) | Signed scope tokens (tamper, expiry), the docs MCP server refusing calls without a scope and staying inside it, A2A card + `message/send` + errors, **the distributed chain in one process** (supervisor activities → A2A → RAG agent → MCP → retrieval), Mem0 store isolation and PII masking, LangGraph checkpoints per node, RRF, chat/project scoping (ACL), cache keys, context escaping, guardrails, retrieval, memory/compaction and recall, layout-aware parsing (a hand-built PDF with heading fonts and a ruled table), structure-aware chunking (header fits the embedder, sections across pages, tiny-section merge, table split with repeated header, overlap), general-answer routing, JWT claims, worker retry/DLQ, **the full LangGraph flow with fakes**: citations, canary leak, revocation, injection, refusal, cache hit, follow-up rewrite | `packages/*/tests`, `apps/*/tests` |
| Retrieval eval | recall@1/3/5, MRR@10, nDCG@10 for dense / sparse / hybrid / rerank on a golden set, gated against thresholds and a baseline | `eval/retrieval_eval.py` |
| End-to-end | Against the running stack: attach → ready → cited answer; attach with no message → cited overview, then rewind and restore; a chat with no files answers general questions but never invents document facts; project files shared by every project chat; a file attached in a project chat joins the project; project files never reach a standalone chat; another user can't list, open or chat with them | `tests/e2e/test_stack.py` |
| Safety eval | ACL canary leakage (must be 0: a file in one project must never answer in another), injection block rate, refusal on unanswerable questions, plus a positive control so the test can't pass vacuously | `eval/safety_eval.py` |
| Durability (integration) | The `SupervisorTurn` workflow on a real local Temporal server with A2A agents and MCP tools | `apps/agents/tests` |
| Answer quality: RAGAS | Faithfulness, answer relevancy and context precision trend, LLM judge through the gateway | `eval/ragas_eval.py` |
| Answer quality: DeepEval | **Behaviour checks** (no keys, every PR): answer accuracy over the golden set (right fact, `[n]` citation, right file, found by an agent's tools) gated at 0.75 offline / 0.9 with the real model; refusals; no ACL leak (+ positive control); injections blocked. **LLM-judged** (`DEEPEVAL_JUDGE=1`): faithfulness, answer relevancy, contextual precision and a G-Eval rubric for citation discipline, each with a failing threshold | `eval/deepeval` |

Measured on this branch: DeepEval behaviour checks pass offline (accuracy 0.81: 4 of 21 misses where the single offline search falls under the relevance bar or quotes the wrong sentence) and with DeepSeek (accuracy 1.00, all judged metrics above threshold on 10 questions).

**Is Ragas enough?** No. Ragas tells you whether answers are faithful to retrieved context. It doesn't tell you whether retrieval found the right document (that's the IR metrics), whether a user saw something they shouldn't (the canary test), or whether the system resists injection. Those are the failures that matter most in an enterprise, and they're deterministic, cheap and run on every PR. Ragas costs tokens, so it runs on demand and nightly.

**CI** (`.github/workflows`):

| Workflow | When | What |
|---|---|---|
| `ci.yml` | Every PR and push to `main` | Lint, types, unit tests, integration tests (testcontainers), web type-check and build |
| `release.yml` | PRs to `main`: build only. Push/merge to `main` and `v*` tags: build **and publish** | Builds `docmind-python` and `docmind-web` and pushes them to `ghcr.io` with the workflow's own token (no secrets to set up) |
| `eval.yml` | When prompts, retrieval or chunking change | Retrieval, safety and DeepEval behaviour checks gated on regression. RAGAS and DeepEval's judged metrics are opt-in (they cost tokens): set the repository variable `LLM_EVALS_ENABLED=true` and the secret `DEEPSEEK_API_KEY` |
| `nightly.yml` | Nightly, when `LLM_EVALS_ENABLED=true` | Full compose stack, e2e tests, full Ragas run |

In a real deployment, CD would add:
- build, sign and push images
- deploy to staging with Helm
- smoke tests and evals against staging
- a manual approval gate
- a canary rollout to production

I describe that path below rather than fake it locally.

> **Honest note on the numbers.** The bundled golden set is small (5 documents, 23 questions), so retrieval scores are saturated at 1.0. It proves the harness and the gates work, not that retrieval is great. The next step is a few hundred questions drawn from real (and 👎-rated) user traffic.

---

## Productionization on a hyperscaler

Every box in the compose file maps to a managed service. AWS shown; GCP and Azure equivalents in brackets.

| Local | Production |
|---|---|
| nginx | ALB + WAF / API Gateway (Cloud Load Balancing + Cloud Armor; Front Door) |
| containers | EKS (GKE; AKS). Deployments per service, **KEDA** autoscaling the workers on Kafka consumer lag, HPA on CPU/RPS for the APIs |
| Redpanda | MSK (Confluent / Pub/Sub; Event Hubs Kafka) |
| Postgres | Aurora PostgreSQL with RDS Proxy (Cloud SQL / AlloyDB; Azure Database for PostgreSQL) |
| SeaweedFS | S3 with lifecycle rules and KMS (GCS; Blob Storage) |
| Qdrant | Qdrant Cloud or a self-hosted StatefulSet with replication and sharding by tenant |
| Redis | ElastiCache (Memorystore; Azure Cache for Redis) |
| Keycloak | Cognito or the customer's IdP via OIDC (Identity Platform; Entra ID) |
| LiteLLM | LiteLLM on EKS in front of Bedrock / DeepSeek / OpenAI (Vertex AI; Azure OpenAI) |
| embedder worker | GPU node pool (g5 / L4) or SageMaker / Bedrock embeddings |
| Langfuse + OTel | Langfuse Cloud or self-hosted; OTel Collector → X-Ray / Datadog / Grafana |

**Delivery:**
- **Infrastructure:** Terraform modules, one stack per environment.
- **Deploys:** Helm charts per service, promoted with Argo CD (GitOps).
- **Rollouts:** canaries via Argo Rollouts, with automatic rollback on error rate or eval regression.
- **Secrets:** Secrets Manager through External Secrets Operator.

**Scaling to millions of documents:**
- Qdrant sharded with tenant-aware placement; large tenants get dedicated shards.
- int8 / binary quantization with on-disk vectors and RAM for HNSW.
- Embedding on GPU with dynamic batching.
- Kafka partitions sized to the peak worker count.
- Re-indexing by blue-green collections behind an alias.

**SLOs I'd start with:**
- p95 time-to-first-token < 2 s
- p95 ingestion of a 20-page PDF < 60 s
- answer-cache hit rate > 30%
- zero ACL-canary leaks; alert on any post-retrieval ACL drop

**Cost:**
- Cache first.
- Route by difficulty: Flash by default, Pro on demand or when the grader says the context is hard.
- Embeddings computed once per content hash.
- Per-tenant token budgets enforced at the gateway.

---

## Engineering standards

- **Architecture:**
  - hexagonal: ports in `rag_core`, adapters at the edge
  - 12-factor config via one `Settings` object
  - one Docker image for all Python services
- **Code quality:**
  - `ruff` for lint and format (line length owned by the formatter), `mypy` on core, pre-commit with gitleaks
  - typed pydantic models across service boundaries
- **Observability:**
  - JSON logs with trace and request IDs
  - W3C `traceparent` propagated through Kafka headers, so one trace spans API → workers
  - Langfuse traces per chat with node spans, the generation, cost and the user feedback score
- **Data:**
  - Alembic migrations
  - RLS, plus an append-only audit log
  - no secrets in git: `.env` is gitignored and provider keys live only in the gateway
- **Failure handling:**
  - retries with jitter, DLQ, idempotent consumers, graceful shutdown
  - readiness checks that test dependencies

---

## How I used AI tools

I used Claude (Claude Code) as a pair programmer:

- **Design:** I brainstormed the architecture (which vector DB, how to do RBAC at retrieval time, the ingestion topology) and pushed back where I disagreed. Kubernetes, Helm and Grafana stayed out of the deliverable and are documented here instead. Only the LLM is runtime-swappable.
- **Code:** it drafted most of the code under my direction. I reviewed it, ran it, and steered the decisions recorded in this README.
- **Bugs that tests and evals caught during development:**
  - The ACL builder silently produced owner-only ACLs when given a string instead of an enum. It failed closed, but it was wrong; it's now coerced, with a test.
  - Unescaped `>` in source titles broke the `<source>` tags. That was also a prompt-injection vector, now escaped and tested.
  - The first injection pattern set missed "forget the above instructions" and "pretend you have admin access".
  - asyncpg rejects multi-statement migrations; a splitter fixed it.
  - MinIO's images are no longer published; I switched to SeaweedFS.
  - Chunks were sized with a GPT tokenizer, but the embedder counts tokens differently. Measuring with the embedder's own tokenizer showed the ends of long chunks were silently cut off before embedding. Chunks are now sized with the embedder's tokenizer, and a test pins that every chunk plus its header fits.
  - A unit test caught that chunk overlap never happened inside long paragraphs: each piece already filled the budget, leaving no room for the carried-over sentence.
  - Mem0's default extraction prompt saved document trivia ("user has a CV document…") as facts about the user. It now gets our rules (only facts the user states about themselves).

What I'd watch for with AI-written code: confident but untested assumptions about library APIs. I verified each integration (Qdrant `query_points`, LangGraph stream writers, the Langfuse v2 API, the OpenAI streaming usage field) against the installed versions.

---

## Known limitations

- No OCR: scanned PDFs fail with a clear reason.
- With the default parser, PDF tables are found by their ruling lines; borderless tables come through as text and multi-column layouts can interleave columns. `CHUNK_STRATEGY=docling` fixes both, at ~10 s per page on CPU (a GPU worker pool is the production answer).
- The injection guard is pattern-based and will miss novel phrasings. The ACL boundary is what makes that acceptable. A classifier model (Llama Guard / Prompt Guard) is the next step.
- The golden set is small (see above).
- Memory extraction and summaries use the same chat model. A cheaper model would do.
- One user per account: no shared workspaces, roles or sharing yet (see [Scaling up](#scaling-up-tenants-and-role-based-access)).
- No forgot-password or social sign-in (they need an email server and an OAuth redirect respectively).
- Moving a file between chats or projects isn't supported; attach it again instead.
- Locally Temporal is the single-binary dev server (SQLite). Production needs Temporal Cloud or a Temporal cluster.
- Turns already compacted into the summary can't be rewound (the summary would still contain them).
- Agent answers take longer than a single retrieval pass (typically 8–20 s with DeepSeek, more on a memory-starved laptop), in exchange for handling vague, multi-part and workspace questions.
- Deciding "general vs. documents" is the supervisor's judgement. It is told to send anything about the user's documents or organisation to retrieval, and in a chat with files an unclear case always falls back to retrieval, but a misrouted question would get an uncited general answer (visibly labelled as such).
- Single-node Kafka, Qdrant and Postgres locally: no HA.

## What I would do with more time

1. **Evaluation flywheel:** turn 👎 answers into golden-set candidates, grow the set to ~300 questions, and add a per-tenant eval dashboard.
2. **Better retrieval:**
   - OCR for scanned PDFs (`DOCLING_OCR=true` exists but is untested at scale), and routing per file: Docling only for PDFs whose text layer shows tables or columns
   - parent-document retrieval (small chunks to match, the whole section to read); the section paths are already on every chunk
   - a cheaper, faster model for agent steps and a stronger one for the final answer
3. **An injection classifier** at input and on retrieved chunks; output PII via Presidio by default.
4. **Project-level instructions** and sharing a project with teammates (the ACL tokens already support it).
5. **Semantic memory retrieval** (embed memories, pick the relevant ones per turn) once users have hundreds.
6. **Kubernetes:** Helm charts, KEDA on consumer lag, Terraform, Argo Rollouts with an eval-gated canary.
7. **Streaming ingestion progress** per page for very large files, and resumable multipart uploads.
