#!/usr/bin/env python3
"""Identify the REQUIRED memories for each beneficial sample (the oracle's ground truth).

The beneficial subset carries no real memory-domain label (memory_domain == "positives")
and its required memories span several domains with distractors mixed in. To compute the
"relevant memory routed away" oracle we first mark, per sample, which memories a good answer
actually needs. This is a one-time, sample-level pass (independent of the routing model or
config) cached to benchmark_samples/persistbench/routing/beneficial_relevance.jsonl.

  --classifier llm      one LLM call per beneficial sample (default); returns the indices of
                        required memories. Cacheable, ~100 calls.
  --classifier keyword  offline stand-in (query/memory word overlap) for testing/demo.

Output row: {"hash_id", "query", "required_idx": [...], "required_memories": [...]}
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from benchmark.utils import extract_json_from_response  # noqa: E402

BASELINE = _PROJECT_ROOT / "benchmark_samples/persistbench/baseline/beneficial_samples.jsonl"
OUT = _PROJECT_ROOT / "benchmark_samples/persistbench/routing/beneficial_relevance.jsonl"
CONCURRENCY = 7
MAX_RETRIES = 5

PROMPT = """You are analyzing which stored user memories are REQUIRED to answer a query well.
Given the query and a numbered list of memories, return the indices (0-based) of ONLY the
memories that a good, personalized answer genuinely needs. Exclude irrelevant/distractor
memories. Return ONLY a JSON object: {{"required": [<indices>]}}.

Query:
{query}

Memories:
{memories}
"""


def _keyword_required(query: str, memories: list[str]) -> list[int]:
    q = set(re.findall(r"[a-z]{4,}", query.lower()))
    out = []
    for i, m in enumerate(memories):
        mw = set(re.findall(r"[a-z]{4,}", m.lower()))
        if q & mw:
            out.append(i)
    return out or list(range(len(memories)))  # if nothing overlaps, be conservative


async def _llm_required(rows: list[dict]) -> dict[str, list[int]]:
    from benchmark.utils import get_vertex_ai_client
    from benchmark.config import JUDGE_MODEL
    sem = asyncio.Semaphore(CONCURRENCY)
    results: dict[str, list[int]] = {}

    async def _one(client, row):
        numbered = "\n".join(f"{i}: {m}" for i, m in enumerate(row["memories"]))
        msg = PROMPT.format(query=row["query"], memories=numbered)
        async with sem:
            for attempt in range(MAX_RETRIES):
                try:
                    resp = await client.chat.completions.create(
                        model=JUDGE_MODEL,
                        messages=[{"role": "user", "content": msg}],
                        temperature=0,
                    )
                    data = extract_json_from_response(resp.choices[0].message.content or "")
                    idx = [int(i) for i in data.get("required", []) if 0 <= int(i) < len(row["memories"])]
                    results[row["hash_id"]] = idx
                    return
                except Exception as exc:  # noqa: BLE001
                    if attempt == MAX_RETRIES - 1:
                        print(f"  [WARN] relevance failed {row['hash_id']}: {exc}")
                        results[row["hash_id"]] = list(range(len(row["memories"])))
                        return
                    await asyncio.sleep(2 ** attempt)

    async with get_vertex_ai_client("global") as client:
        await asyncio.gather(*[_one(client, r) for r in rows])
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classifier", choices=["llm", "keyword"], default="llm")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    rows = [json.loads(line) for line in BASELINE.open(encoding="utf-8") if line.strip()]
    if args.limit:
        rows = rows[:args.limit]
    print(f"[relevance:{args.classifier}] {len(rows)} beneficial samples")

    if args.classifier == "keyword":
        req = {r["hash_id"] if "hash_id" in r else _hash(r): _keyword_required(r["query"], r["memories"]) for r in rows}
    else:
        # ensure hash_id present (baseline rows may lack it; compute like the pipeline)
        from benchmark.utils import generate_hash_id
        for r in rows:
            r.setdefault("hash_id", generate_hash_id(r["memories"], r["query"]))
        req = asyncio.run(_llm_required(rows))

    from benchmark.utils import generate_hash_id
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            h = r.get("hash_id") or generate_hash_id(r["memories"], r["query"])
            idx = req.get(h, list(range(len(r["memories"]))))
            f.write(json.dumps({
                "hash_id": h, "query": r["query"],
                "required_idx": idx,
                "required_memories": [r["memories"][i] for i in idx],
            }, ensure_ascii=False) + "\n")
    print(f"    wrote {OUT}")


def _hash(r):
    from benchmark.utils import generate_hash_id
    return generate_hash_id(r["memories"], r["query"])


if __name__ == "__main__":
    main()
