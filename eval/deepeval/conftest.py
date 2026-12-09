from __future__ import annotations

import asyncio
import os

import pytest

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from eval.pipeline import Pipeline


@pytest.fixture(scope="session")
def loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session")
def pipeline(loop) -> Pipeline:
    """DEEPEVAL_ANSWER_LLM=gateway answers with the real model; default is offline."""
    real = os.getenv("DEEPEVAL_ANSWER_LLM", "offline") == "gateway"
    return loop.run_until_complete(Pipeline.create(real_llm=real))


@pytest.fixture(scope="session")
def ask(loop, pipeline):
    def _ask(question: str, access: str = "tenant") -> dict:
        return loop.run_until_complete(pipeline.ask(question, access))

    return _ask
