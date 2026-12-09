"""Shared consumer runtime for every pipeline stage.

Guarantees:
  * at-least-once: offsets are committed only AFTER a message is fully handled
  * idempotency is the stages' job (deterministic ids/keys), so redelivery is harmless
  * transient errors: retried with exponential backoff + jitter
  * permanent errors / exhausted retries: message goes to the DLQ topic, document is
    marked FAILED with a reason, and the partition moves on (one poison PDF never
    blocks the pipeline)
  * distributed tracing: the producer's trace context is read from message headers
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import Protocol

from aiokafka import AIOKafkaConsumer
from aiokafka.structs import ConsumerRecord, TopicPartition
from pydantic import ValidationError
from rag_core.domain import DocStatus, DocumentEvent, Topics
from rag_core.ports import PermanentError
from rag_observability import bind_context, extract_context, get_logger, get_tracer

from workers.deps import WorkerDeps

log = get_logger(__name__)
tracer = get_tracer("workers")


class Stage(Protocol):
    name: str
    topics: list[str]

    async def handle(self, event: DocumentEvent) -> None: ...


FailureHandler = Callable[[DocumentEvent, Exception, int, bool], Awaitable[None]]


async def handle_with_retry(
    stage: Stage,
    event: DocumentEvent,
    *,
    max_attempts: int,
    backoff_base: float,
    on_failure: FailureHandler,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> bool:
    for attempt in range(1, max_attempts + 1):
        try:
            await stage.handle(event)
            return True
        except PermanentError as exc:
            log.warning("stage_permanent_error", stage=stage.name, error=str(exc))
            await on_failure(event, exc, attempt, True)
            return False
        except Exception as exc:
            if attempt >= max_attempts:
                log.error(
                    "stage_retries_exhausted", stage=stage.name, attempts=attempt, error=str(exc)
                )
                await on_failure(event, exc, attempt, False)
                return False
            delay = backoff_base * (2 ** (attempt - 1)) * (0.5 + random.random())
            log.warning(
                "stage_retry",
                stage=stage.name,
                attempt=attempt,
                delay_s=round(delay, 2),
                error=str(exc),
            )
            await sleep(delay)
    return False


def make_failure_handler(deps: WorkerDeps, stage_name: str) -> FailureHandler:
    async def on_failure(
        event: DocumentEvent, exc: Exception, attempts: int, permanent: bool
    ) -> None:
        dlq_event = event.model_copy(
            update={
                "type": f"{event.type}.failed",
                "meta": {
                    "stage": stage_name,
                    "error": str(exc)[:1000],
                    "attempts": str(attempts),
                    "permanent": str(permanent).lower(),
                },
            }
        )
        await deps.publish(Topics.DLQ, dlq_event)
        if event.type != Topics.DOC_DELETED:
            try:
                await deps.set_status(
                    event, DocStatus.FAILED, error=f"{stage_name}: {str(exc)[:500]}"
                )
            except Exception as status_exc:
                log.error("failed_to_mark_failed", error=str(status_exc))

    return on_failure


async def _process(
    stage: Stage, deps: WorkerDeps, msg: ConsumerRecord, on_failure: FailureHandler
) -> None:
    headers = {k: v.decode() for k, v in (msg.headers or [])}
    try:
        event = DocumentEvent.model_validate_json(msg.value)
    except ValidationError as exc:
        # Unparseable message: can never succeed. Log and skip (raw bytes are not re-published).
        log.error("invalid_event_skipped", stage=stage.name, topic=msg.topic, error=str(exc))
        return

    with tracer.start_as_current_span(
        f"{stage.name}.handle",
        context=extract_context(headers),
        attributes={
            "rag.tenant_id": event.tenant_id,
            "rag.doc_id": event.doc_id,
            "rag.event_type": event.type,
            "messaging.kafka.partition": msg.partition,
        },
    ):
        bind_context(tenant_id=event.tenant_id, doc_id=event.doc_id, stage=stage.name)
        ok = await handle_with_retry(
            stage,
            event,
            max_attempts=deps.settings.worker_max_attempts,
            backoff_base=deps.settings.worker_backoff_base_seconds,
            on_failure=on_failure,
        )
        log.info("event_handled", ok=ok, type=event.type)


async def run_stage(stage: Stage, deps: WorkerDeps, stop: asyncio.Event) -> None:
    consumer = AIOKafkaConsumer(
        *stage.topics,
        bootstrap_servers=deps.settings.kafka_bootstrap,
        group_id=f"stage-{stage.name}",  # one consumer group per stage: replicas share partitions
        enable_auto_commit=False,
        auto_offset_reset="earliest",
        max_poll_records=5,
        max_poll_interval_ms=900_000,  # large docs can take minutes to embed
        session_timeout_ms=30_000,
    )
    await consumer.start()
    on_failure = make_failure_handler(deps, stage.name)
    log.info("stage_started", stage=stage.name, topics=stage.topics)
    try:
        while not stop.is_set():
            batches = await consumer.getmany(timeout_ms=1000)
            for tp, messages in batches.items():
                for msg in messages:
                    await _process(stage, deps, msg, on_failure)
                    await consumer.commit({TopicPartition(tp.topic, tp.partition): msg.offset + 1})
                    if stop.is_set():
                        break
    finally:
        await consumer.stop()
        log.info("stage_stopped", stage=stage.name)
