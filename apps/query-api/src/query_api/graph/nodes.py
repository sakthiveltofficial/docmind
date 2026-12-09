"""LangGraph nodes for one chat turn.

    guard_input -> cache_lookup -> supervisor -> authorize -> generate -> guard_output
         |               |                                 |
         v               v                                 v
    respond_refusal  respond_cached                  respond_refusal

The supervisor and its agents (ReAct, tool calls) live in query_api/agents; generate is the
writer and guard_output the verifier.

Nodes stream UI events through LangGraph's custom stream writer ("status", "sources",
"token"); each node is timed and traced (OpenTelemetry span + Langfuse span).
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Awaitable, Callable
from functools import wraps
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from rag_core.domain.models import Citation, RetrievedChunk
from rag_core.ports import LLMUsage
from rag_core.prompts import (
    PROMPT_VERSION,
    build_answer_messages,
    build_general_messages,
    is_refusal,
)
from rag_core.services.cache_keys import answer_key
from rag_core.services.context import build_context
from rag_core.services.guardrails import (
    REFUSAL_BLOCKED,
    REFUSAL_NOT_FOUND,
    check_input,
    check_output,
    contains_injection,
)
from rag_observability import get_logger, get_tracer

from query_api.deps import QueryDeps
from query_api.graph.state import ChatState

log = get_logger(__name__)
tracer = get_tracer("query-graph")

Node = Callable[[ChatState, RunnableConfig], Awaitable[dict[str, Any]]]


def _deps(config: RunnableConfig) -> QueryDeps:
    return config["configurable"]["deps"]


def _trace(config: RunnableConfig) -> Any:
    return config["configurable"].get("trace")


def _emit(event: dict[str, Any]) -> None:
    # No writer exists outside streaming mode (e.g. graph.invoke in tests).
    with contextlib.suppress(Exception):
        get_stream_writer()(event)


def traced(name: str) -> Callable[[Node], Node]:
    def decorator(fn: Node) -> Node:
        @wraps(fn)
        async def wrapper(state: ChatState, config: RunnableConfig) -> dict[str, Any]:
            trace = _trace(config)
            span = trace.span(name=name) if trace is not None else None
            start = time.perf_counter()
            with tracer.start_as_current_span(f"graph.{name}"):
                out = dict(await fn(state, config) or {})
            ms = round((time.perf_counter() - start) * 1000, 1)
            if span is not None:
                span.end(
                    output={k: _summ(v) for k, v in out.items() if k != "timings"},
                    metadata={"ms": ms},
                )
            out["timings"] = {name: ms}
            return out

        return wrapper

    return decorator


def _summ(v: Any) -> Any:
    """Keep traces small and free of document content: counts and ids, not text."""
    if isinstance(v, list):
        if v and isinstance(v[0], RetrievedChunk):
            return [
                {"doc_id": c.doc_id, "point_id": c.point_id, "score": round(c.score, 4)} for c in v
            ]
        return len(v)
    if isinstance(v, str):
        return v[:200]
    return v if isinstance(v, int | float | bool | type(None)) else str(type(v).__name__)


def cache_prompt_version(state: ChatState) -> str:
    """Prompt version + user profile: personalised answers must not be shared via the cache."""
    return f"{PROMPT_VERSION}:{state.get('profile_fp') or 'none'}"


def _cache_scope(state: ChatState, deps: QueryDeps) -> str:
    return f"v{state['index_version']}:{deps.llm.model_id}:{cache_prompt_version(state)}"


async def _stream_text(text: str) -> None:
    for i, word in enumerate(text.split(" ")):
        _emit({"type": "token", "text": word if i == 0 else f" {word}"})


# ----------------------------------------------------------------------------- nodes


@traced("guard_input")
async def guard_input(state: ChatState, config: RunnableConfig) -> dict[str, Any]:
    deps = _deps(config)
    res = check_input(state["question"], deps.settings.max_question_chars)
    if not res.allowed:
        log.warning("input_blocked", reason=res.reason)
        return {"refusal": "blocked", "blocked_reason": res.reason, "flags": res.flags}
    return {"flags": res.flags}


@traced("cache_lookup")
async def cache_lookup(state: ChatState, config: RunnableConfig) -> dict[str, Any]:
    """Only first-turn questions are cached: follow-ups depend on conversation context."""
    deps = _deps(config)
    if state.get("history") or state.get("summary"):
        return {}
    key = answer_key(
        tenant_id=state["tenant_id"],
        index_version=state["index_version"],
        acl_fp=state["acl_fp"],
        llm_model=deps.llm.model_id,
        prompt_version=cache_prompt_version(state),
        query=state["question"],
    )
    hit = await deps.cache.get_json(key)
    if hit:
        return {"cached": {**hit, "kind": "exact"}}
    if deps.semcache is None or not deps.settings.semantic_cache_enabled:
        return {}
    vector = await deps.dense.embed_query(state["question"])
    hit = await deps.semcache.lookup(
        vector,
        tenant_id=state["tenant_id"],
        acl_fp=state["acl_fp"],
        scope=_cache_scope(state, deps),
        threshold=deps.settings.semantic_cache_threshold,
    )
    if hit:
        return {"cached": {**hit, "kind": "semantic"}, "query_vector": vector}
    return {"query_vector": vector}


@traced("authorize")
async def authorize(state: ChatState, config: RunnableConfig) -> dict[str, Any]:
    """Defence in depth: the vector filter already enforced ACLs; this re-checks the final
    chunks against Postgres so a revocation takes effect immediately. Any drop here means
    index/DB drift and is logged as an alertable metric."""
    deps = _deps(config)
    chunks = state.get("chunks") or []
    # Only the user's files need the re-check: web results are public and workspace facts
    # describe this chat itself.
    files = [c for c in chunks if c.kind == "file"]
    if not files:
        return {"chunks": chunks, "acl_dropped": 0}
    allowed = await deps.acl.readable(
        state["tenant_id"], sorted({c.doc_id for c in files}), state["scope"].principals
    )
    kept = [c for c in chunks if c.kind != "file" or c.doc_id in allowed]
    dropped = len(chunks) - len(kept)
    if dropped:
        log.warning("acl_mismatch_dropped", dropped=dropped)
    return {"chunks": kept, "acl_dropped": dropped}


@traced("generate")
async def generate(state: ChatState, config: RunnableConfig) -> dict[str, Any]:
    deps = _deps(config)
    ctx = build_context(state["chunks"], deps.settings.evidence_token_budget)
    _emit({"type": "sources", "citations": [c.model_dump() for c in ctx.citations]})
    _emit({"type": "status", "stage": "generating"})

    injection_flags = [c.point_id for c in state["chunks"] if contains_injection(c.text)]
    if injection_flags:
        log.warning("indirect_injection_in_sources", points=len(injection_flags))

    # History is already budgeted by short-term memory (compaction), see query_api/memory.py.
    messages = build_answer_messages(
        state["question"],
        ctx.text,
        state.get("history") or [],
        profile=state.get("profile") or "",
        summary=state.get("summary") or "",
    )

    trace = _trace(config)
    generation = (
        trace.generation(
            name="answer",
            model=deps.llm.model_id,
            input=[{"role": m["role"], "chars": len(m["content"])} for m in messages],
            metadata={"prompt_version": PROMPT_VERSION, "context_tokens": ctx.tokens},
        )
        if trace is not None
        else None
    )
    parts: list[str] = []
    usage = None
    async for delta in deps.llm.stream(messages, deps.settings.llm_max_tokens):
        if delta.text:
            parts.append(delta.text)
            _emit({"type": "token", "text": delta.text})
        if delta.usage:
            usage = delta.usage
    answer = "".join(parts).strip()
    spent = state.get("agent_usage")
    if spent and usage:  # report the whole turn: agent steps + the written answer
        usage = LLMUsage(
            input_tokens=usage.input_tokens + spent.input_tokens,
            output_tokens=usage.output_tokens + spent.output_tokens,
        )
    if generation is not None:
        generation.end(
            output=answer[:2000],
            usage={"input": usage.input_tokens, "output": usage.output_tokens} if usage else None,
        )
    return {
        "answer": answer,
        "citations": ctx.citations,
        "usage": usage,
        "injection_flags": injection_flags,
    }


@traced("generate_general")
async def generate_general(state: ChatState, config: RunnableConfig) -> dict[str, Any]:
    """A direct answer for requests that need neither the user's files nor the web (chat,
    general knowledge, writing help, "remember that..."). No sources, so no citations; the
    prompt forbids stating facts about the user's documents or organisation."""
    deps = _deps(config)
    _emit({"type": "sources", "citations": []})
    _emit({"type": "status", "stage": "generating"})
    messages = build_general_messages(
        state["question"],
        state.get("history") or [],
        profile=state.get("profile") or "",
        summary=state.get("summary") or "",
        memory_enabled=bool(state.get("memory_enabled")),
        has_files=bool(state.get("has_files")),
    )
    parts: list[str] = []
    usage = None
    async for delta in deps.llm.stream(messages, deps.settings.llm_max_tokens):
        if delta.text:
            parts.append(delta.text)
            _emit({"type": "token", "text": delta.text})
        if delta.usage:
            usage = delta.usage
    spent = state.get("agent_usage")
    if spent and usage:
        usage = LLMUsage(
            input_tokens=usage.input_tokens + spent.input_tokens,
            output_tokens=usage.output_tokens + spent.output_tokens,
        )
    return {
        "answer": deps.pii.mask("".join(parts).strip()),
        "citations": [],
        "cited": [],
        "grounded": True,  # nothing to ground: it is labelled as a general answer instead
        "refusal": None,
        "usage": usage,
    }


@traced("guard_output")
async def guard_output(state: ChatState, config: RunnableConfig) -> dict[str, Any]:
    deps = _deps(config)
    answer = state.get("answer", "")
    refusal = is_refusal(answer)
    check = check_output(answer, len(state.get("citations") or []), is_refusal=refusal)
    return {
        "answer": deps.pii.mask(check.text),
        "grounded": check.grounded,
        "cited": check.cited,
        "refusal": "not_found" if refusal else None,
    }


@traced("respond_refusal")
async def respond_refusal(state: ChatState, config: RunnableConfig) -> dict[str, Any]:
    text = REFUSAL_BLOCKED if state.get("refusal") == "blocked" else REFUSAL_NOT_FOUND
    _emit({"type": "sources", "citations": []})
    await _stream_text(text)
    return {
        "answer": text,
        "citations": [],
        "cited": [],
        "grounded": True,
        "refusal": state.get("refusal") or "not_found",
    }


@traced("respond_cached")
async def respond_cached(state: ChatState, config: RunnableConfig) -> dict[str, Any]:
    cached = state["cached"] or {}
    citations = [Citation(**c) for c in cached.get("citations", [])]
    _emit({"type": "sources", "citations": [c.model_dump() for c in citations]})
    await _stream_text(cached.get("answer", ""))
    return {
        "answer": cached.get("answer", ""),
        "citations": citations,
        "cited": [c.index for c in citations],
        "grounded": True,
    }


# ----------------------------------------------------------------------------- routing


def after_guard(state: ChatState) -> str:
    return "respond_refusal" if state.get("refusal") else "cache_lookup"


def after_cache(state: ChatState) -> str:
    return "respond_cached" if state.get("cached") else "supervisor"
