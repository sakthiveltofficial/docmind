"""DeepEval judge model: any model behind the LiteLLM gateway (OpenAI-compatible API), so
evaluation uses the same provider keys and spend tracking as the product."""

from __future__ import annotations

import json
import re
from typing import Any

from deepeval.models import DeepEvalBaseLLM
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


class GatewayJudge(DeepEvalBaseLLM):
    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self.model_name = model
        url = f"{base_url.rstrip('/')}/v1"
        self._sync = OpenAI(base_url=url, api_key=api_key, timeout=120)
        self._async = AsyncOpenAI(base_url=url, api_key=api_key, timeout=120)
        super().__init__(model)

    def load_model(self) -> Any:
        return self._async

    def get_model_name(self) -> str:
        return f"{self.model_name} (LiteLLM gateway)"

    @staticmethod
    def _request(prompt: str, schema: type[BaseModel] | None) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object"}
            kwargs["messages"][0]["content"] += (
                "\n\nReply with JSON only, matching this schema:\n"
                + json.dumps(schema.model_json_schema())
            )
        return kwargs

    @staticmethod
    def _parse(text: str, schema: type[BaseModel] | None) -> Any:
        if schema is None:
            return text
        return schema.model_validate_json(_FENCE.sub("", text.strip()))

    def generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        resp = self._sync.chat.completions.create(
            model=self.model_name, **self._request(prompt, schema)
        )
        return self._parse(resp.choices[0].message.content or "", schema)

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        resp = await self._async.chat.completions.create(
            model=self.model_name, **self._request(prompt, schema)
        )
        return self._parse(resp.choices[0].message.content or "", schema)
