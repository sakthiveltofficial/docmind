"""LLM adapters.

GatewayLLM talks to the LiteLLM proxy using the OpenAI-compatible API. The proxy owns
provider routing, fallbacks, retries, per-key budgets and spend tracking, so switching
between Claude, GPT, Gemini or a local Ollama model is a config change (LLM_MODEL), not code.

ExtractiveLLM is an offline, deterministic stand-in used for CI/e2e tests and for running
the whole stack without any API key. It picks the best-matching sentences from the
sources and cites them - honest "extractive QA", not generation.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncOpenAI
from rag_core.ports import LLMDelta, LLMUsage, ToolCall, ToolTurn
from rag_core.prompts import NOT_FOUND_MARKER
from rag_core.services.agent_protocol import offline_tool_turn


def _args(raw: str | None) -> dict[str, Any]:
    try:
        data = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


class GatewayLLM:
    def __init__(self, *, base_url: str, api_key: str, model: str, timeout: float) -> None:
        self._model = model
        self._c = AsyncOpenAI(
            base_url=f"{base_url.rstrip('/')}/v1", api_key=api_key, timeout=timeout, max_retries=2
        )

    @property
    def model_id(self) -> str:
        return self._model

    async def stream(
        self, messages: list[dict[str, str]], max_tokens: int
    ) -> AsyncIterator[LLMDelta]:
        # No temperature/top_p: several current models reject sampling params, and the
        # gateway runs with drop_params for the ones that don't.
        resp = await self._c.chat.completions.create(
            model=self._model,
            messages=messages,  # type: ignore[arg-type]
            max_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )
        async for chunk in resp:
            if chunk.choices:
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    yield LLMDelta(text=delta.content)
            if chunk.usage:
                yield LLMDelta(
                    usage=LLMUsage(
                        input_tokens=chunk.usage.prompt_tokens or 0,
                        output_tokens=chunk.usage.completion_tokens or 0,
                    )
                )

    async def complete(self, messages: list[dict[str, str]], max_tokens: int) -> str:
        resp = await self._c.chat.completions.create(
            model=self._model,
            messages=messages,  # type: ignore[arg-type]
            max_tokens=max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()

    async def call_tools(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], max_tokens: int
    ) -> ToolTurn:
        resp = await self._c.chat.completions.create(
            model=self._model,
            messages=messages,  # type: ignore[arg-type]
            tools=tools,  # type: ignore[arg-type]
            tool_choice="auto",
            max_tokens=max_tokens,
        )
        msg = resp.choices[0].message
        calls = [
            ToolCall(id=tc.id, name=tc.function.name, arguments=_args(tc.function.arguments))
            for tc in (msg.tool_calls or [])
            if getattr(tc, "function", None) is not None
        ]
        usage = (
            LLMUsage(
                input_tokens=resp.usage.prompt_tokens or 0,
                output_tokens=resp.usage.completion_tokens or 0,
            )
            if resp.usage
            else None
        )
        return ToolTurn(text=(msg.content or "").strip(), tool_calls=calls, usage=usage)


_SOURCE_RE = re.compile(r'<source id="(\d+)"[^>]*>\n(.*?)\n</source>', re.DOTALL)
_QUESTION_RE = re.compile(r"Question:\s*(.+?)\n\nAnswer with citations:", re.DOTALL)
_LATEST_RE = re.compile(r"Latest message:\s*(.+?)\n\nStandalone query:", re.DOTALL)
_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = set(
    [
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "of",
        "to",
        "in",
        "on",
        "for",
        "and",
        "or",
        "with",
        "what",
        "who",
        "when",
        "where",
        "why",
        "how",
        "do",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "our",
        "we",
        "you",
        "your",
        "i",
        "me",
        "my",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "there",
        "their",
        "about",
        "from",
        "by",
        "as",
        "at",
        "much",
        "many",
        "any",
        "tell",
        "please",
    ]
)


def _words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOP and len(w) > 1}


class ExtractiveLLM:
    @property
    def model_id(self) -> str:
        return "extractive-offline"

    def _answer(self, messages: list[dict[str, str]]) -> str:
        prompt = messages[-1]["content"]
        q = _QUESTION_RE.search(prompt)
        question = _words(q.group(1) if q else prompt)
        best: list[tuple[float, int, str]] = []
        for sid, body in _SOURCE_RE.findall(prompt):
            for sent in _SENT_RE.split(body.replace("\n", " ")):
                sent = sent.strip()
                if len(sent) < 15:
                    continue
                overlap = len(question & _words(sent))
                if overlap:
                    best.append((overlap, int(sid), sent))
        best.sort(key=lambda b: (-b[0], b[1]))
        # 30% of the question's words, capped at 2: a multi-part question shares only a couple of
        # words with the sentence that answers each part.
        need = min(2.0, 0.3 * (len(question) or 1))
        top = [b for b in best[:2] if b[0] >= need]
        if not top:
            return f"{NOT_FOUND_MARKER}."
        return " ".join(f"{s.rstrip('.')} [{sid}]." for _, sid, s in top)

    async def stream(
        self, messages: list[dict[str, str]], max_tokens: int
    ) -> AsyncIterator[LLMDelta]:
        answer = self._answer(messages)
        for i, word in enumerate(answer.split(" ")):
            yield LLMDelta(text=word if i == 0 else f" {word}")
        yield LLMDelta(usage=LLMUsage(input_tokens=0, output_tokens=len(answer.split())))

    async def complete(self, messages: list[dict[str, str]], max_tokens: int) -> str:
        m = _LATEST_RE.search(messages[-1]["content"])
        return m.group(1).strip() if m else messages[-1]["content"].strip()

    async def call_tools(self, messages, tools, max_tokens) -> ToolTurn:  # type: ignore[no-untyped-def]
        return offline_tool_turn(messages, tools)
