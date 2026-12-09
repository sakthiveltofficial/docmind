"""After the graph: persist the turn, audit, usage, cache write and trace update.

Kept outside the graph so a failure here can be reported without affecting what the
user already saw, and so the graph itself stays side-effect-light and easy to test.
"""

from __future__ import annotations

from typing import Any

from rag_adapters.db import Database, repo
from rag_core.domain.models import Citation, Principal
from rag_core.services.cache_keys import answer_key
from rag_core.services.ids import sha256_hex
from rag_observability import get_logger

from query_api.graph.nodes import cache_prompt_version
from query_api.graph.state import ChatState

log = get_logger(__name__)


def cited_citations(final: ChatState) -> list[Citation]:
    cited = set(final.get("cited") or [])
    return [c for c in final.get("citations") or [] if c.index in cited]


async def finalize_turn(
    *,
    db: Database,
    deps: Any,
    principal: Principal,
    conversation_id: str,
    message_id: str,
    final: ChatState,
    latency_ms: int,
    trace_id: str | None,
) -> dict[str, Any]:
    answer = final.get("answer", "")
    citations = cited_citations(final)
    cached = final.get("cached")
    refusal = final.get("refusal")
    usage = final.get("usage")
    context_docs = sorted({c.doc_id for c in final.get("citations") or []})

    async with db.tenant_session(principal.tenant_id) as s:
        await repo.add_message(
            s,
            id=message_id,
            conversation_id=conversation_id,
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            role="assistant",
            content=answer,
            citations=[c.model_dump() for c in citations],
            agent_steps=final.get("agent_steps") or [],
            trace_id=trace_id,
            cached=bool(cached),
            grounded=bool(final.get("grounded", True)),
            mode=final.get("mode") or "documents",
            latency_ms=latency_ms,
            model=deps.llm.model_id,
        )
        # Audit: who asked what, and which documents' content was shown to the model.
        await repo.add_audit(
            s,
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            action="chat.answer",
            query_hash=sha256_hex(final.get("question", ""))[:32],
            doc_ids=context_docs,
            message_id=message_id,
            meta={
                "cached": (cached or {}).get("kind") if cached else None,
                "refusal": refusal,
                "flags": final.get("flags") or [],
                "acl_dropped": final.get("acl_dropped", 0),
                "model": deps.llm.model_id,
                "agent": final.get("agent"),
            },
        )
        await repo.add_usage(
            s,
            principal.tenant_id,
            input_tokens=usage.input_tokens if usage else 0,
            output_tokens=usage.output_tokens if usage else 0,
            cache_hit=bool(cached),
        )

    # Cache only fresh, grounded, first-turn, non-refusal answers.
    if (
        not cached
        and not refusal
        and final.get("mode") != "general"  # personal / conversational: never shared
        and final.get("grounded")
        and not final.get("history")
        and not final.get("summary")
    ):
        value = {"answer": answer, "citations": [c.model_dump() for c in citations]}
        ttl = deps.settings.answer_cache_ttl_seconds
        key = answer_key(
            tenant_id=principal.tenant_id,
            index_version=final["index_version"],
            acl_fp=final["acl_fp"],
            llm_model=deps.llm.model_id,
            prompt_version=cache_prompt_version(final),
            query=final["question"],
        )
        try:
            await deps.cache.set_json(key, value, ttl)
            if deps.semcache is not None and final.get("query_vector"):
                await deps.semcache.store(
                    final["query_vector"],
                    tenant_id=principal.tenant_id,
                    acl_fp=final["acl_fp"],
                    scope=f"v{final['index_version']}:{deps.llm.model_id}:{cache_prompt_version(final)}",
                    ttl_seconds=ttl,
                    value=value,
                )
        except Exception as exc:
            log.warning("cache_write_failed", error=str(exc))

    return {
        "message_id": message_id,
        "conversation_id": conversation_id,
        "answer": answer,
        "citations": [c.model_dump() for c in citations],
        "cached": (cached or {}).get("kind") if cached else None,
        "refusal": refusal,
        "grounded": bool(final.get("grounded", True)),
        "trace_id": trace_id,
        "latency_ms": latency_ms,
        "model": deps.llm.model_id,
        "usage": {"input": usage.input_tokens, "output": usage.output_tokens} if usage else None,
        "timings": final.get("timings", {}),
        "agent": final.get("agent"),
        "agent_steps": final.get("agent_steps") or [],
        "mode": final.get("mode") or "documents",
    }
