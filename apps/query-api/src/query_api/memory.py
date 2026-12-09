"""Short-term memory (rolling summary + compaction) and long-term memory (user facts).

Design choices worth calling out:
* Long-term memories are extracted ONLY from the user's own messages, never from retrieved
  document text. A memory outlives the conversation, so storing document facts in it would
  let them survive an ACL revocation: memory must not become a side channel around RBAC.
* Compaction is an LLM summary of older turns, persisted on the conversation (summary +
  compacted_count). Raw messages are never deleted: the UI still shows them, the audit trail
  is intact, and only the *prompt* uses the summary.
* Everything here is best-effort: a failed compaction falls back to a deterministic summary,
  a failed memory extraction is logged and ignored. Neither can break a chat turn.
"""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, field
from typing import Any

from rag_adapters.db import Database, repo
from rag_adapters.db.models import Conversation, Message
from rag_core.config import Settings
from rag_core.domain.models import Principal
from rag_core.prompts import (
    build_compact_messages,
    build_system_prompt,
    render_profile,
)
from rag_core.services.memory import (
    ContextUsage,
    compaction_threshold,
    fallback_summary,
    measure_context,
    select_memories,
    split_for_compaction,
    trim_to_budget,
)
from rag_core.services.tokens import count_tokens
from rag_observability import get_logger

from query_api.deps import QueryDeps
from query_api.memory_store import MemoryStore

log = get_logger(__name__)
_background: set[asyncio.Task[Any]] = set()


@dataclass
class Profile:
    instructions: str = ""
    memory_enabled: bool = True
    auto_compact_tokens: int | None = None
    memories: list[str] = field(default_factory=list)

    @property
    def rendered(self) -> str:
        return render_profile(self.instructions, self.memories if self.memory_enabled else [])

    @property
    def fingerprint(self) -> str:
        """Part of the answer-cache key: different instructions/memories -> different answers."""
        rendered = self.rendered
        return hashlib.sha256(rendered.encode()).hexdigest()[:12] if rendered else "none"


async def load_profile(s: Any, settings: Settings, p: Principal, store: MemoryStore) -> Profile:
    us = await repo.get_user_settings(s, p.tenant_id, p.user_id)
    memories: list[str] = []
    if settings.memory_enabled and us.memory_enabled:
        try:
            rows = await store.list(p, settings.memory_max_items)
            memories = select_memories([m["content"] for m in rows], settings.memory_token_budget)
        except Exception:  # memory is best-effort: a store outage must not fail the chat
            log.exception("memory_load_failed")
    return Profile(
        instructions=us.instructions or "",
        memory_enabled=settings.memory_enabled and us.memory_enabled,
        auto_compact_tokens=us.auto_compact_tokens,
        memories=memories,
    )


def as_turns(messages: list[Message]) -> list[dict[str, str]]:
    return [{"role": m.role, "content": m.content} for m in messages]


def min_compact_threshold(settings: Settings) -> int:
    """Fixed cost of any turn + room for at least a few turns of conversation."""
    return settings.context_token_budget + settings.llm_output_reserve + 4_000


def usage_for(
    settings: Settings, profile: Profile, summary: str, history: list[dict[str, str]]
) -> ContextUsage:
    return measure_context(
        window=settings.llm_context_window,
        threshold=compaction_threshold(
            settings.llm_context_window,
            settings.auto_compact_ratio,
            profile.auto_compact_tokens,
            floor=min_compact_threshold(settings),
        ),
        system_prompt=build_system_prompt(),
        instructions=profile.instructions,
        memories=profile.memories if profile.memory_enabled else [],
        summary=summary,
        messages=history,
        sources_budget=settings.context_token_budget,
        output_reserve=settings.llm_output_reserve,
    )


async def summarise(deps: QueryDeps, summary: str, turns: list[dict[str, str]]) -> str:
    if deps.settings.llm_provider == "fake":
        return fallback_summary(summary, turns)
    try:
        text = await deps.llm.complete(build_compact_messages(summary, turns), 600)
        return text.strip() or fallback_summary(summary, turns)
    except Exception:
        log.exception("compaction_llm_failed")
        return fallback_summary(summary, turns)


@dataclass
class ShortTermMemory:
    summary: str
    history: list[dict[str, str]]
    usage: ContextUsage
    compacted: bool = False
    compacted_count: int = 0
    recalled: list[str] = field(default_factory=list)  # compacted turns pulled back verbatim

    def summary_with_recall(self) -> str:
        """The summary the model sees: the gist of older turns, plus the exact older turns
        that matter for this question."""
        if not self.recalled:
            return self.summary
        excerpts = "\n\n".join(self.recalled)
        return (
            f"{self.summary}\n\nExact excerpts from the compacted part of this conversation "
            f"that relate to the latest message:\n{excerpts}"
        ).strip()


RECALL_TURN_CHARS = 1500


def _recall_turns(messages: list[Message], start: int, end: int) -> list[dict[str, Any]]:
    """One recall entry per user message in [start, end), with the answer that followed it."""
    out: list[dict[str, Any]] = []
    for i in range(start, min(end, len(messages))):
        m = messages[i]
        if m.role != "user":
            continue
        nxt = messages[i + 1] if i + 1 < end else None
        answer = nxt.content if nxt is not None and nxt.role == "assistant" else ""
        text = f"User: {m.content.strip()}\nAssistant: {answer.strip()}".strip()
        out.append({"position": i, "text": text[:RECALL_TURN_CHARS]})
    return out


async def _index_recall(
    deps: QueryDeps, principal: Principal, conv_id: str, turns: list[dict[str, Any]]
) -> None:
    if not turns or deps.recall is None:
        return
    vectors = await deps.dense.embed_documents([t["text"] for t in turns])
    await deps.recall.index(
        vectors,
        turns,
        tenant_id=principal.tenant_id,
        user_id=principal.user_id,
        conversation_id=conv_id,
    )


async def recall_for(
    deps: QueryDeps,
    principal: Principal,
    conv_id: str,
    messages: list[Message],
    compacted_count: int,
    question: str,
) -> list[str]:
    """The compacted turns most relevant to `question`, verbatim and within a token budget.
    Best effort: recall must never fail a turn."""
    s = deps.settings
    if deps.recall is None or not compacted_count or not question.strip():
        return []
    try:
        who = {"tenant_id": principal.tenant_id, "user_id": principal.user_id}
        if not await deps.recall.count(**who, conversation_id=conv_id):
            # compacted before recall existed (or the index was reset): index it now
            await _index_recall(
                deps, principal, conv_id, _recall_turns(messages, 0, compacted_count)
            )
        hits = await deps.recall.search(
            await deps.dense.embed_query(question),
            **who,
            conversation_id=conv_id,
            before=compacted_count,
            limit=s.recall_top_k,
            threshold=s.recall_min_score,
        )
    except Exception:
        log.exception("recall_failed")
        return []
    out: list[str] = []
    budget = s.recall_token_budget
    for h in hits:
        cost = count_tokens(h["text"])
        if cost > budget:
            break
        out.append(h["text"])
        budget -= cost
    return out


async def prepare_short_term(
    *,
    db: Database,
    deps: QueryDeps,
    principal: Principal,
    conv: Conversation,
    messages: list[Message],
    profile: Profile,
    question: str,
    force: bool = False,
) -> ShortTermMemory:
    """Return the summary + verbatim history for this turn, compacting first if needed."""
    settings = deps.settings
    summary = conv.summary or ""
    compacted_count = conv.compacted_count or 0
    verbatim = as_turns(messages[compacted_count:])
    pending = [*verbatim, {"role": "user", "content": question}] if question else verbatim
    usage = usage_for(settings, profile, summary, pending)

    compacted = False
    if force or usage.needs_compaction:
        to_fold, keep = split_for_compaction(verbatim, settings.compact_keep_recent_turns)
        if to_fold:
            summary = await summarise(deps, summary, to_fold)
            folded_from = compacted_count
            compacted_count += len(to_fold)
            try:  # keep the folded turns searchable (recall), best effort
                await _index_recall(
                    deps, principal, conv.id, _recall_turns(messages, folded_from, compacted_count)
                )
            except Exception:
                log.exception("recall_index_failed")
            verbatim = keep
            compacted = True
            async with db.tenant_session(principal.tenant_id) as s:
                await repo.update_conversation(
                    s,
                    conv.id,
                    principal.user_id,
                    summary=summary,
                    compacted_count=compacted_count,
                    compactions=(conv.compactions or 0) + 1,
                )
            log.info("conversation_compacted", folded=len(to_fold), kept=len(keep))
            pending = [*verbatim, {"role": "user", "content": question}] if question else verbatim
            usage = usage_for(settings, profile, summary, pending)

    # Safety net: if one huge turn still overflows, keep only the newest turns that fit.
    fixed = usage.used - usage.messages
    budget = max(0, usage.window - fixed)
    if usage.messages > budget:
        verbatim = trim_to_budget(verbatim, budget)
        usage = usage_for(settings, profile, summary, verbatim)
    recalled = await recall_for(deps, principal, conv.id, messages, compacted_count, question)
    return ShortTermMemory(
        summary=summary,
        history=verbatim,
        usage=usage,
        compacted=compacted,
        compacted_count=compacted_count,
        recalled=recalled,
    )


async def _learn(
    store: MemoryStore, deps: QueryDeps, principal: Principal, message: str, conv_id: str
) -> None:
    try:
        count = await store.learn(principal, message, conv_id, deps.llm)
        if count:
            log.info("memories_extracted", count=count)
    except Exception:
        log.exception("memory_extraction_failed")


def schedule_memory_extraction(
    store: MemoryStore,
    deps: QueryDeps,
    principal: Principal,
    profile: Profile,
    message: str,
    conv_id: str,
) -> None:
    """Fire-and-forget after the answer is streamed (adds no latency to the turn).
    At scale this becomes a Kafka event consumed by a memory worker."""
    if not profile.memory_enabled or deps.settings.llm_provider == "fake":
        return
    task = asyncio.create_task(_learn(store, deps, principal, message, conv_id))
    _background.add(task)
    task.add_done_callback(_background.discard)
