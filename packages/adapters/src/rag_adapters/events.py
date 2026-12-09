"""Kafka (Redpanda locally; MSK / Confluent in production)."""

from __future__ import annotations

import contextlib

from aiokafka import AIOKafkaProducer
from aiokafka.admin import AIOKafkaAdminClient, NewTopic
from aiokafka.errors import TopicAlreadyExistsError


class KafkaPublisher:
    def __init__(self, bootstrap: str) -> None:
        # acks=all + idempotent producer: no lost or duplicated writes on broker retries.
        self._p = AIOKafkaProducer(
            bootstrap_servers=bootstrap,
            acks="all",
            enable_idempotence=True,
            linger_ms=5,
        )

    async def start(self) -> None:
        await self._p.start()

    async def stop(self) -> None:
        await self._p.stop()

    async def publish(self, topic: str, value: bytes, key: str, headers: dict[str, str]) -> None:
        await self._p.send_and_wait(
            topic,
            value=value,
            key=key.encode(),
            headers=[(k, v.encode()) for k, v in headers.items()],
        )


async def ensure_topics(
    bootstrap: str, topics: list[str], partitions: int, replication: int = 1
) -> None:
    """Partitions bound parallelism: N partitions -> up to N workers per stage."""
    admin = AIOKafkaAdminClient(bootstrap_servers=bootstrap)
    await admin.start()
    try:
        existing = set(await admin.list_topics())
        missing = [
            NewTopic(name=t, num_partitions=partitions, replication_factor=replication)
            for t in topics
            if t not in existing
        ]
        if missing:
            with contextlib.suppress(TopicAlreadyExistsError):
                await admin.create_topics(missing)
    finally:
        await admin.close()
