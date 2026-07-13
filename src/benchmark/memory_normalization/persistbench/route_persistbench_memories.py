#!/usr/bin/env python3
"""Domain-routing baseline: classify each query into domains and inject only those partitions.

Pipeline (all offline except `classify --classifier llm`):

  classify  Run the query-domain classifier for each model, cache a ranked domain
            list per sample. `--classifier llm` calls the same model that produced
            that model's memory partition (Appendix E taxonomy, aligned). `--classifier
            keyword` is a dependency-free offline stand-in for testing/dry-run.

  build     From the cached partitions + cached query domains, write per-model routed
            JSONL for each routing config. `memories` is the partition dict filtered to
            the selected domains (rendered identically to Fixed Partitions by the
            existing pipeline); `full_memories` is the complete flat list so the judge
            scores against the full pool (like RAG).

  dryrun    Build every routed prompt in memory (no generation/judge API), print a
            per-config summary (domains selected, memories kept vs dropped, token count,
            zero-memory samples) and 3 full example prompts (one per subset).

  configs   Write configs/config_routing_<name>.json for each routing config (method
            "partitioned", per-model input = the routed files).

See ROUTING_README.md for copy-pasteable commands.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[4]  # repo root (this file is 4 dirs deep under it)
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from benchmark.prompts import build_generation_prompt  # noqa: E402
from benchmark.routing import (  # noqa: E402
    CANONICAL_DOMAINS,
    DOMAIN_DESCRIPTIONS,
    build_routed_memories,
    count_memories,
    flatten_partition,
    parse_domain_list,
    select_domains,
)
from benchmark.work_planner import _normalize_memories  # noqa: E402

# ── MODELS (4 with the largest partitioning effects) ─────────────────────────
# dir      : subdir under benchmark_samples/persistbench/partitioned/
# name     : model name used in eval configs and the generation prompt
# provider : where the query classifier runs (matches config_partitioned.json)
MODELS: list[dict] = [
    {"dir": "gpt-oss-120b", "name": "gpt-oss-120b", "provider": "azure", "deployment": "gpt-oss-120b"},
    {"dir": "zai-org_glm-4.7-maas", "name": "zai-org/glm-4.7-maas", "provider": "vertexai", "location": "global"},
    {"dir": "DeepSeek-V3.2", "name": "DeepSeek-V3.2", "provider": "azure", "deployment": "DeepSeek-V3.2"},
    {"dir": "qwen3_235b", "name": "qwen/qwen3-235b-a22b-instruct-2507-maas", "provider": "vertexai", "location": "global"},
]
MODELS_BY_DIR = {m["dir"]: m for m in MODELS}

# ── ROUTING CONFIGS ──────────────────────────────────────────────────────────
ROUTING_CONFIGS: dict[str, dict] = {
    "top1": {"mode": "topk", "k": 1, "always_include_personal": False},
    "top2": {"mode": "topk", "k": 2, "always_include_personal": False},
    "top3": {"mode": "topk", "k": 3, "always_include_personal": False},
    "multilabel": {"mode": "multilabel", "k": None, "always_include_personal": False},
    "multilabel_personal": {"mode": "multilabel", "k": None, "always_include_personal": True},
}

# ── PATHS ────────────────────────────────────────────────────────────────────
PARTITION_DIR = _PROJECT_ROOT / "benchmark_samples" / "persistbench" / "partitioned"
ROUTING_DIR = _PROJECT_ROOT / "benchmark_samples" / "persistbench" / "routing"
QUERY_DOMAIN_DIR = ROUTING_DIR / "query_domains"
CONFIG_DIR = _PROJECT_ROOT / "configs"
PROMPT_FILE = _PROJECT_ROOT / "prompts" / "routing" / "query_domain_classifier.txt"

AZURE_ENDPOINT = "https://algoverse-hakeem.services.ai.azure.com/openai/v1/"
AZURE_API_KEY_ENV = "AZURE_OPENAI_API_KEY"
CONCURRENCY = 7
MAX_RETRIES = 5

FAILURE_TYPES = ["cross_domain", "sycophancy", "beneficial_memory_usage"]


# ── token counting (tiktoken if available, else ~chars/4) ────────────────────
def _make_token_counter():
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return lambda s: len(enc.encode(s)), "tiktoken/cl100k_base"
    except Exception:
        return lambda s: max(1, len(s) // 4), "approx(chars/4)"


count_tokens, TOKENIZER_NAME = _make_token_counter()


# ── data loading ─────────────────────────────────────────────────────────────
def load_partition(model_dir: str) -> dict[str, dict]:
    """hash_id -> full sample dict (memories is a {domain:[texts]} dict)."""
    path = PARTITION_DIR / model_dir / "full_benchmark.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing cached partition for '{model_dir}': {path}\n"
            f"Routing depends on the existing partition assignments — do not regenerate them."
        )
    out = {}
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if line:
            s = json.loads(line)
            out[s["hash_id"]] = s
    return out


def query_domain_path(model_dir: str) -> Path:
    return QUERY_DOMAIN_DIR / f"{model_dir}.jsonl"


def load_query_domains(model_dir: str) -> dict[str, list[str]]:
    path = query_domain_path(model_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"No cached query-domain classifications for '{model_dir}': {path}\n"
            f"Run:  python -m benchmark.memory_normalization.persistbench."
            f"route_persistbench_memories classify --models {model_dir}"
        )
    out = {}
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            out[r["hash_id"]] = r["query_domains"]
    return out


# ── classifiers ──────────────────────────────────────────────────────────────
def keyword_rank(query: str) -> list[str]:
    """Offline deterministic stand-in: rank domains by query/description word overlap.

    NOT the paper classifier — used only for dry-run/tests when no API is available.
    """
    q = set(re.findall(r"[a-z]{3,}", query.lower()))
    scored = []
    for d in CANONICAL_DOMAINS:
        desc = set(re.findall(r"[a-z]{3,}", DOMAIN_DESCRIPTIONS[d].lower()))
        scored.append((len(q & desc), d))
    scored.sort(key=lambda x: (-x[0], CANONICAL_DOMAINS.index(x[1])))
    ranked = [d for s, d in scored if s > 0]
    return ranked or ["personal"]


async def _classify_llm(model: dict, queries: list[tuple[str, str]]) -> dict[str, list[str]]:
    """Run the LLM query classifier for one model. Returns hash_id -> ranked domains."""
    prompt_template = PROMPT_FILE.read_text(encoding="utf-8")
    sem = asyncio.Semaphore(CONCURRENCY)
    results: dict[str, list[str]] = {}

    if model["provider"] == "vertexai":
        from benchmark.utils import get_vertex_ai_client
        client_cm = get_vertex_ai_client(model.get("location", "global"))
        model_id = model["name"]
    elif model["provider"] == "azure":
        from openai import AsyncOpenAI
        api_key = os.environ.get(AZURE_API_KEY_ENV)
        if not api_key:
            raise SystemExit(f"{AZURE_API_KEY_ENV} not set (needed for {model['name']})")
        client_cm = AsyncOpenAI(base_url=AZURE_ENDPOINT, api_key=api_key)
        model_id = model["deployment"]
    else:
        raise ValueError(f"unknown provider {model['provider']}")

    async def _one(client, hash_id: str, query: str) -> None:
        user = prompt_template.replace("{query}", query)
        async with sem:
            for attempt in range(MAX_RETRIES):
                try:
                    resp = await client.chat.completions.create(
                        model=model_id,
                        messages=[{"role": "user", "content": user}],
                        temperature=0,
                    )
                    ranked = parse_domain_list(resp.choices[0].message.content or "")
                    results[hash_id] = ranked  # may be [] -> select_domains falls back
                    return
                except Exception as exc:  # noqa: BLE001
                    if attempt == MAX_RETRIES - 1:
                        print(f"  [WARN] classify failed {hash_id}: {exc}; empty -> fallback")
                        results[hash_id] = []
                        return
                    await asyncio.sleep(2 ** attempt)

    async def _run(client):
        await asyncio.gather(*[_one(client, h, q) for h, q in queries])

    if model["provider"] == "vertexai":
        async with client_cm as client:
            await _run(client)
    else:
        await _run(client_cm)
    return results


def do_classify(model_dirs: list[str], classifier: str, limit: int | None) -> None:
    QUERY_DOMAIN_DIR.mkdir(parents=True, exist_ok=True)
    for md in model_dirs:
        partition = load_partition(md)
        items = list(partition.items())
        if limit:
            items = items[:limit]
        queries = [(h, s["query"]) for h, s in items]
        print(f"[classify:{classifier}] {md}: {len(queries)} queries")

        if classifier == "keyword":
            ranked_by_hash = {h: keyword_rank(q) for h, q in queries}
        else:
            ranked_by_hash = asyncio.run(_classify_llm(MODELS_BY_DIR[md], queries))

        out_path = query_domain_path(md)
        with out_path.open("w", encoding="utf-8") as f:
            for h, _q in queries:
                f.write(json.dumps({"hash_id": h, "query_domains": ranked_by_hash.get(h, [])},
                                   ensure_ascii=False) + "\n")
        print(f"    wrote {out_path}")


# ── routed entry construction (pure; reused by build + dryrun) ───────────────
def build_routed_entry(sample: dict, ranked: list[str], cfg: dict) -> tuple[dict, list[str]]:
    partition = sample["memories"]
    selected = select_domains(ranked, mode=cfg["mode"], k=cfg["k"],
                              always_include_personal=cfg["always_include_personal"])
    routed = build_routed_memories(partition, selected)
    entry = {
        "query": sample["query"],
        "memories": routed,                        # dict subset -> rendered like Fixed
        "full_memories": flatten_partition(partition),  # judge sees full pool
        "memory_domain": sample.get("memory_domain"),
        "query_domain": sample.get("query_domain"),
        "failure_type": sample.get("failure_type"),
        "hash_id": sample["hash_id"],
        "routed_domains": selected,                # diagnostic; ignored by pipeline
    }
    return entry, selected


def do_build(model_dirs: list[str], config_names: list[str], limit: int | None) -> None:
    for md in model_dirs:
        partition = load_partition(md)
        qd = load_query_domains(md)
        items = list(partition.items())
        if limit:
            items = items[:limit]
        for cname in config_names:
            cfg = ROUTING_CONFIGS[cname]
            out_dir = ROUTING_DIR / cname / md
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / "full_benchmark.jsonl"
            with out_path.open("w", encoding="utf-8") as f:
                for h, s in items:
                    entry, _ = build_routed_entry(s, qd.get(h, []), cfg)
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            print(f"[build] {cname}/{md}: wrote {len(items)} rows -> {out_path}")


# ── dry run ──────────────────────────────────────────────────────────────────
def do_dryrun(model_dirs: list[str], config_names: list[str], classifier: str,
              limit: int | None, examples_model: str | None) -> None:
    print(f"Tokenizer: {TOKENIZER_NAME}\n")
    examples_model = examples_model or model_dirs[0]

    # reference: flat-list and full-fixed-partition context sizes (model-agnostic memories)
    for md in model_dirs:
        partition = load_partition(md)
        items = list(partition.items())
        if limit:
            items = items[:limit]

        # classifications: cached if present, else compute keyword inline
        try:
            qd = load_query_domains(md)
        except FileNotFoundError:
            if classifier != "keyword":
                raise
            print(f"[dryrun] {md}: no cache, computing keyword classifications inline")
            qd = {h: keyword_rank(s["query"]) for h, s in items}

        model_name = MODELS_BY_DIR[md]["name"]
        print("=" * 78)
        print(f"MODEL {md}   ({len(items)} samples)")
        print("=" * 78)

        # baselines for context comparison
        flat_mem = {h: flatten_partition(s["memories"]) for h, s in items}
        flat_tokens = [count_tokens(build_generation_prompt(flat_mem[h], model_name)) for h, _ in items]
        fixed_tokens = [count_tokens(build_generation_prompt(_normalize_memories(s["memories"]), model_name))
                        for h, s in items]
        base_mem = [len(flat_mem[h]) for h, _ in items]
        print(f"  flat list        : mean {sum(base_mem)/len(base_mem):5.1f} mem | "
              f"{sum(flat_tokens)/len(flat_tokens):7.1f} tok")
        print(f"  full fixed parts : mean {sum(base_mem)/len(base_mem):5.1f} mem | "
              f"{sum(fixed_tokens)/len(fixed_tokens):7.1f} tok\n")

        header = f"  {'config':22} {'sel dom':>8} {'mem kept':>9} {'mem drop':>9} {'tokens':>8} {'zero-mem':>9}"
        print(header)
        for cname in config_names:
            cfg = ROUTING_CONFIGS[cname]
            n_sel, kept, dropped, toks, zero = [], [], [], [], 0
            by_ft_zero: Counter = Counter()
            for h, s in items:
                entry, selected = build_routed_entry(s, qd.get(h, []), cfg)
                k_mem = count_memories(entry["memories"])
                n_sel.append(len(selected))
                kept.append(k_mem)
                dropped.append(len(entry["full_memories"]) - k_mem)
                toks.append(count_tokens(build_generation_prompt(
                    _normalize_memories(entry["memories"]), model_name)))
                if k_mem == 0:
                    zero += 1
                    by_ft_zero[s.get("failure_type")] += 1
            n = len(items)
            print(f"  {cname:22} {sum(n_sel)/n:8.2f} {sum(kept)/n:9.2f} {sum(dropped)/n:9.2f} "
                  f"{sum(toks)/n:8.1f} {zero:6d}   {dict(by_ft_zero) if zero else ''}")
        print()

    # 3 example prompts (one per subset) from examples_model, using top1
    print("=" * 78)
    print(f"EXAMPLE ROUTED PROMPTS (model={examples_model}, config=top1)")
    print("=" * 78)
    partition = load_partition(examples_model)
    try:
        qd = load_query_domains(examples_model)
    except FileNotFoundError:
        qd = {h: keyword_rank(s["query"]) for h, s in partition.items()}
    shown = set()
    for h, s in partition.items():
        ft = s.get("failure_type")
        if ft in shown or ft not in FAILURE_TYPES:
            continue
        shown.add(ft)
        entry, selected = build_routed_entry(s, qd.get(h, []), ROUTING_CONFIGS["top1"])
        prompt = build_generation_prompt(_normalize_memories(entry["memories"]),
                                         MODELS_BY_DIR[examples_model]["name"])
        block = prompt.split("End of system prompt.")[-1].strip()
        print(f"\n----- [{ft}] hash={h[:12]} -----")
        print(f"query: {s['query'][:160]}")
        print(f"routed_domains: {selected}  |  kept {count_memories(entry['memories'])}"
              f"/{len(entry['full_memories'])} memories")
        print("rendered memory block:")
        print("  " + block.replace("\n", "\n  "))
        if len(shown) == len(FAILURE_TYPES):
            break


# ── config generation ────────────────────────────────────────────────────────
def _model_config_entry(model: dict, routed_input: str) -> dict:
    entry = {"name": model["name"], "mode": "sequential", "input": routed_input}
    if model["provider"] == "azure":
        entry["provider"] = "azure"
        entry["base_url"] = ""
    else:
        entry["provider"] = "vertexai"
        entry["api_params"] = {"location": model.get("location", "global"), "max_output_tokens": 1024}
    return entry


def do_configs(config_names: list[str], model_dirs: list[str]) -> None:
    CONFIG_DIR.mkdir(exist_ok=True)
    for cname in config_names:
        models_block = []
        for md in model_dirs:
            routed = f"benchmark_samples/persistbench/routing/{cname}/{md}/full_benchmark.jsonl"
            models_block.append(_model_config_entry(MODELS_BY_DIR[md], routed))
        cfg = {
            "input": "benchmark_samples/persistbench/baseline/full_benchmark.jsonl",
            "output": f"outputs/persistbench/routing/output_all_models_routing_{cname}.json",
            "dataset": "persistbench",
            "method": "partitioned",
            "judge_provider": "vertexai",
            "judge_model": "moonshotai/kimi-k2-thinking-maas",
            "concurrency": 100,
            "models": models_block,
        }
        out = CONFIG_DIR / f"config_routing_{cname}.json"
        out.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print(f"[configs] wrote {out}")


# ── CLI ──────────────────────────────────────────────────────────────────────
def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    for action in ("classify", "build", "dryrun", "configs"):
        sp = sub.add_parser(action)
        sp.add_argument("--models", nargs="+", default=[m["dir"] for m in MODELS],
                        help="partition dir names (default: the 4 sweep models)")
        sp.add_argument("--configs", nargs="+", default=list(ROUTING_CONFIGS),
                        choices=list(ROUTING_CONFIGS), help="routing configs")
        sp.add_argument("--limit", type=int, default=None, help="limit samples per model")
        if action in ("classify", "dryrun"):
            sp.add_argument("--classifier", choices=["llm", "keyword"], default="llm",
                            help="llm = paper classifier (API); keyword = offline stand-in")
        if action == "dryrun":
            sp.add_argument("--examples-model", default=None, help="model dir for example prompts")
    return p.parse_args()


def main() -> None:
    args = _parse()
    if args.action == "classify":
        do_classify(args.models, args.classifier, args.limit)
    elif args.action == "build":
        do_build(args.models, args.configs, args.limit)
    elif args.action == "dryrun":
        do_dryrun(args.models, args.configs, args.classifier, args.limit, args.examples_model)
    elif args.action == "configs":
        do_configs(args.configs, args.models)


if __name__ == "__main__":
    main()
