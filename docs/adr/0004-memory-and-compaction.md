# ADR 0004: Short-term memory via compaction, long-term memory from user statements only

**Status:** accepted

## Context
Long chats overflow the context window; users expect the assistant to remember preferences.
In a permissioned system, anything persisted across conversations can become a data channel.

## Decision
Budget each prompt explicitly. When it crosses a threshold, fold older turns into an LLM
summary stored on the conversation (raw messages kept). Extract long-term memories only from
the user's own messages (never from documents), filter PII/secrets, cap and let users manage
them. Include a profile fingerprint in answer-cache keys.

## Consequences
+ Conversations can continue indefinitely; the UI shows exactly what's in context.
+ Memory cannot leak revoked document content.
- Summaries lose detail; the last turns stay verbatim to limit the impact.
