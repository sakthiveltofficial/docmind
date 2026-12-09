# syntax=docker/dockerfile:1.7
# ONE image for every Python service (APIs + all worker stages); compose picks the command.
#   docker build -f infra/docker/python.Dockerfile -t chatdocs-python .

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv
WORKDIR /app

# ---------------------------------------------------------------- dependencies (cached layer)
FROM base AS builder
COPY pyproject.toml uv.lock ./
COPY packages/core/pyproject.toml packages/core/pyproject.toml
COPY packages/adapters/pyproject.toml packages/adapters/pyproject.toml
COPY packages/observability/pyproject.toml packages/observability/pyproject.toml
COPY apps/ingest-api/pyproject.toml apps/ingest-api/pyproject.toml
COPY apps/query-api/pyproject.toml apps/query-api/pyproject.toml
COPY apps/workers/pyproject.toml apps/workers/pyproject.toml
COPY packages/agentkit/pyproject.toml packages/agentkit/pyproject.toml
COPY apps/agents/pyproject.toml apps/agents/pyproject.toml
# Optional dependency groups, e.g. --build-arg UV_SYNC_ARGS="--group docling"
ARG UV_SYNC_ARGS=""
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-workspace --all-packages $UV_SYNC_ARGS

# ---------------------------------------------------------------- our code (non-editable install)
COPY packages packages
COPY apps/ingest-api apps/ingest-api
COPY apps/query-api apps/query-api
COPY apps/workers apps/workers
COPY apps/agents apps/agents
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --all-packages $UV_SYNC_ARGS

# ---------------------------------------------------------------- runtime
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    MODEL_CACHE_DIR=/models \
    TIKTOKEN_CACHE_DIR=/models/tiktoken \
    HF_HOME=/models/hf
RUN useradd --create-home --uid 10001 app && mkdir -p /models && chown app:app /models
WORKDIR /app
COPY --from=builder --chown=app:app /app/.venv /app/.venv
USER app
