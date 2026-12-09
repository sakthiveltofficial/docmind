"""LLM tracing with Langfuse: each chat turn is one trace with spans for every graph step
(cache, rewrite, retrieval, rerank, generation) plus token usage, cost and user feedback.

Observability must never break a request: when Langfuse is not configured, or fails,
every call here becomes a no-op.
"""

from __future__ import annotations

import contextlib
from typing import Any

from rag_observability.logging import get_logger

log = get_logger(__name__)


class _NoopObservation:
    id: str | None = None

    def span(self, **_: Any) -> _NoopObservation:
        return self

    def generation(self, **_: Any) -> _NoopObservation:
        return self

    def end(self, **_: Any) -> None:
        return None

    def update(self, **_: Any) -> None:
        return None


class _SafeObservation:
    """Wraps a Langfuse observation so exceptions are logged, not raised."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    @property
    def id(self) -> str | None:
        return getattr(self._inner, "id", None)

    def _call(self, method: str, **kwargs: Any) -> Any:
        try:
            return getattr(self._inner, method)(**kwargs)
        except Exception as exc:
            log.warning("langfuse_call_failed", method=method, error=str(exc))
            return None

    def span(self, **kwargs: Any) -> _SafeObservation | _NoopObservation:
        inner = self._call("span", **kwargs)
        return _SafeObservation(inner) if inner is not None else _NoopObservation()

    def generation(self, **kwargs: Any) -> _SafeObservation | _NoopObservation:
        inner = self._call("generation", **kwargs)
        return _SafeObservation(inner) if inner is not None else _NoopObservation()

    def end(self, **kwargs: Any) -> None:
        self._call("end", **kwargs)

    def update(self, **kwargs: Any) -> None:
        self._call("update", **kwargs)


class LLMTracer:
    def __init__(self, public_key: str | None, secret_key: str | None, host: str) -> None:
        self._client: Any = None
        if public_key and secret_key:
            try:
                from langfuse import Langfuse

                self._client = Langfuse(public_key=public_key, secret_key=secret_key, host=host)
            except Exception as exc:
                log.warning("langfuse_init_failed", error=str(exc))

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def trace(self, **kwargs: Any) -> _SafeObservation | _NoopObservation:
        if not self._client:
            return _NoopObservation()
        try:
            return _SafeObservation(self._client.trace(**kwargs))
        except Exception as exc:
            log.warning("langfuse_trace_failed", error=str(exc))
            return _NoopObservation()

    def score(self, *, trace_id: str, name: str, value: float, comment: str | None = None) -> None:
        if not self._client:
            return
        try:
            self._client.score(trace_id=trace_id, name=name, value=value, comment=comment)
        except Exception as exc:
            log.warning("langfuse_score_failed", error=str(exc))

    def flush(self) -> None:
        if self._client:
            with contextlib.suppress(Exception):
                self._client.flush()
