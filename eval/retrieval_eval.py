"""Retrieval quality per mode (dense / sparse / hybrid RRF / hybrid+rerank).

    uv run python -m eval.retrieval_eval [--compare eval/baseline.json] [--out file]

Metrics are document-level (a hit = any chunk of the expected document):
recall@k, MRR@10, nDCG@10. Exits non-zero if a gated metric drops below its absolute
threshold or regresses more than `max_regression` vs the baseline: this is the CI gate.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from pathlib import Path

from eval.common import COLLECTION, ROOT, SCOPES, build_index, load_golden, write_json

MODES = ("dense", "sparse", "hybrid", "rerank")


def _doc_ranking(chunks) -> list[str]:
    seen: list[str] = []
    for c in chunks:
        if c.doc_id not in seen:
            seen.append(c.doc_id)
    return seen


def score(ranked: list[str], expected: str) -> dict[str, float]:
    rank = ranked.index(expected) + 1 if expected in ranked else None
    return {
        "recall@1": float(rank is not None and rank <= 1),
        "recall@3": float(rank is not None and rank <= 3),
        "recall@5": float(rank is not None and rank <= 5),
        "mrr@10": 1.0 / rank if rank and rank <= 10 else 0.0,
        "ndcg@10": 1.0 / math.log2(rank + 1) if rank and rank <= 10 else 0.0,
    }


async def run() -> dict:
    index = await build_index()
    golden = [g for g in load_golden() if g["expected_doc"]]
    totals = {m: {} for m in MODES}
    per_question = []
    for g in golden:
        res = await index.retrieval.retrieve(
            g["question"], SCOPES[g["access"]], COLLECTION, mode="rerank"
        )
        row = {"id": g["id"]}
        for mode in MODES:
            s = score(_doc_ranking(res.final(mode)), g["expected_doc"])
            row[mode] = s["recall@5"]
            for k, v in s.items():
                totals[mode][k] = totals[mode].get(k, 0.0) + v
        per_question.append(row)
    n = len(golden)
    summary = {m: {k: round(v / n, 4) for k, v in totals[m].items()} for m in MODES}
    return {"n": n, "modes": summary, "per_question": per_question}


def gate(result: dict, baseline_path: str | None) -> list[str]:
    thresholds = json.loads((ROOT / "thresholds.json").read_text())
    failures = []
    for mode, metrics in thresholds["retrieval"].items():
        for metric, minimum in metrics.items():
            got = result["modes"][mode][metric]
            if got < minimum:
                failures.append(f"{mode} {metric}={got} < threshold {minimum}")
    if baseline_path and Path(baseline_path).exists():
        base = json.loads(Path(baseline_path).read_text())
        for mode, metrics in base["modes"].items():
            for metric, old in metrics.items():
                new = result["modes"][mode][metric]
                if old - new > thresholds["max_regression"]:
                    failures.append(f"{mode} {metric} regressed {old} -> {new}")
    return failures


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare")
    ap.add_argument("--out")
    args = ap.parse_args()
    result = asyncio.run(run())
    write_json(
        args.out,
        {k: v for k, v in result.items() if k != "per_question"}
        | {"per_question": result["per_question"]},
    )
    failures = gate(result, args.compare)
    for f in failures:
        print(f"FAIL: {f}", file=sys.stderr)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
