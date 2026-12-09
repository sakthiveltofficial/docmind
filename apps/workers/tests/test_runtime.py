import pytest
from rag_core.domain import DocumentEvent
from rag_core.ports import PermanentError
from workers.runtime import handle_with_retry
from workers.stages.chunker import contextual_text

pytestmark = pytest.mark.unit


class FlakyStage:
    name = "flaky"
    topics: list[str] = []

    def __init__(self, fail_times: int, exc: type[Exception] = RuntimeError) -> None:
        self.fail_times = fail_times
        self.exc = exc
        self.calls = 0

    async def handle(self, event):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.exc("boom")


EVENT = DocumentEvent(type="doc.uploaded", tenant_id="acme", doc_id="d1")


async def _no_sleep(_):
    return None


async def run(stage, attempts=4):
    failures = []

    async def on_failure(event, exc, attempt, permanent):
        failures.append((attempt, permanent))

    ok = await handle_with_retry(
        stage,
        EVENT,
        max_attempts=attempts,
        backoff_base=0.01,
        on_failure=on_failure,
        sleep=_no_sleep,
    )
    return ok, failures


async def test_transient_errors_are_retried_then_succeed():
    stage = FlakyStage(fail_times=2)
    ok, failures = await run(stage)
    assert ok and stage.calls == 3 and failures == []


async def test_exhausted_retries_go_to_failure_handler():
    stage = FlakyStage(fail_times=10)
    ok, failures = await run(stage, attempts=3)
    assert not ok and stage.calls == 3
    assert failures == [(3, False)]


async def test_permanent_errors_are_not_retried():
    stage = FlakyStage(fail_times=10, exc=PermanentError)
    ok, failures = await run(stage)
    assert not ok and stage.calls == 1
    assert failures == [(1, True)]


def test_contextual_header_is_prepended_for_embedding():
    assert contextual_text("policy.pdf", "Refunds > Exceptions", "body").startswith(
        "policy.pdf > Refunds > Exceptions\n\n"
    )
    assert contextual_text("a.md", None, "body") == "a.md\n\nbody"
