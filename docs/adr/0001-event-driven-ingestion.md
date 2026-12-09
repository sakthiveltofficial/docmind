# ADR 0001: Event-driven ingestion over Kafka with a transactional outbox

**Status:** accepted

## Context
Ingestion stages have very different resource profiles (parsing: I/O; embedding: CPU/GPU).
Uploads arrive in bursts. A failed stage must be retryable without redoing earlier stages.

## Decision
One Kafka topic per stage transition, one consumer group per stage, events carrying pointers
to S3 artifacts (claim-check). The API never publishes directly: it writes an outbox row in
the same transaction as the state change; a relay publishes it.

## Consequences
+ Stages scale and fail independently; a backlog shows up as consumer lag (KEDA scales on it).
+ Any stage can be replayed from its input artifact.
+ No lost or phantom events from dual writes.
- More components than a task queue; eventual consistency (status updates via SSE).
