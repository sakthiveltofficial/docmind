"""Transactional outbox relay.

The API writes a document row AND its event in ONE Postgres transaction (outbox table).
This relay publishes pending rows to Kafka. Without it, a crash between "DB commit" and
"Kafka publish" would leave a document stuck in QUEUED forever.

Several replicas can run: rows are claimed with FOR UPDATE SKIP LOCKED. If publishing
fails mid-batch the transaction rolls back and rows are re-sent (at-least-once; consumers
are idempotent).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from datetime import UTC, datetime, timedelta

from rag_adapters.db import repo
from rag_adapters.db.models import Outbox
from rag_observability import get_logger
from sqlalchemy import delete

from workers.deps import WorkerDeps

log = get_logger(__name__)


async def relay_once(deps: WorkerDeps, batch: int = 100) -> int:
    async with deps.db.system_session() as s:
        rows = await repo.claim_outbox(s, batch)
        now = datetime.now(UTC)
        for row in rows:
            await deps.publisher.publish(
                row.topic, json.dumps(row.payload).encode(), row.key, dict(row.headers or {})
            )
            row.published_at = now
            row.attempts += 1
        return len(rows)


async def purge_published(deps: WorkerDeps, older_than: timedelta = timedelta(days=1)) -> None:
    async with deps.db.system_session() as s:
        await s.execute(
            delete(Outbox).where(
                Outbox.published_at.is_not(None),
                Outbox.published_at < datetime.now(UTC) - older_than,
            )
        )


async def run_relay(deps: WorkerDeps, stop: asyncio.Event, idle_sleep: float = 0.3) -> None:
    log.info("relay_started")
    loops = 0
    while not stop.is_set():
        try:
            sent = await relay_once(deps)
            if sent:
                log.info("outbox_published", count=sent)
            loops += 1
            if loops % 2000 == 0:
                await purge_published(deps)
        except Exception as exc:
            log.error("relay_error", error=str(exc))
            sent = 0
            await asyncio.sleep(2)
        if not sent:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=idle_sleep)
    log.info("relay_stopped")
