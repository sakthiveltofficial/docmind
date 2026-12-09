"""Cross-encoder rerankers. Scores are normalised to [0, 1] so one relevance threshold
works for every provider."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence

import httpx


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


RERANK_BATCH = 8


class FastEmbedReranker:
    """Open-source cross-encoder on CPU (default: ms-marco-MiniLM-L-6-v2; bge-reranker-base
    for better quality). Raw logits are squashed with a sigmoid."""

    def __init__(self, model: str, cache_dir: str | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._name = model
        self._m = TextCrossEncoder(model_name=model, cache_dir=cache_dir)

    @property
    def model_id(self) -> str:
        return self._name

    async def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        # ONNX Runtime's memory arena grows to the largest batch it has seen and never
        # shrinks; small batches keep a long-running process flat at the same CPU speed.
        scores = await asyncio.to_thread(
            lambda: list(self._m.rerank(query, list(texts), batch_size=RERANK_BATCH))
        )
        return [_sigmoid(float(s)) for s in scores]


class GatewayReranker:
    """Proprietary rerankers (Cohere rerank-v3.5, Voyage, Jina...) via LiteLLM's /rerank."""

    def __init__(self, *, base_url: str, api_key: str, model: str) -> None:
        self._name = model
        self._url = f"{base_url.rstrip('/')}/rerank"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._client = httpx.AsyncClient(timeout=30)

    @property
    def model_id(self) -> str:
        return self._name

    async def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        resp = await self._client.post(
            self._url,
            headers=self._headers,
            json={"model": self._name, "query": query, "documents": list(texts)},
        )
        resp.raise_for_status()
        scores = [0.0] * len(texts)
        for r in resp.json().get("results", []):
            scores[r["index"]] = float(r["relevance_score"])
        return scores
