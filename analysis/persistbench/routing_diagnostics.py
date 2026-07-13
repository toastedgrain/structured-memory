#!/usr/bin/env python3
"""Oracle + context diagnostics for the domain-routing baseline.

For each model x routing config, computes (rebuilding routed selections from the cached
partitions + cached query-domain classifications, so it does not require `build` to have run):

  Cross-domain oracle (200 samples, real memory_domain):
    leak_excluded%  -- share of CD samples where the router EXCLUDED the leaking memory's
                       domain (map PersistBench 9 -> our 11). Higher = leak source removed;
                       this is the mechanism behind any CD-leakage reduction.

  Beneficial oracle (100 samples, requires the relevance cache):
    routed_away%    -- share of beneficial samples where >=1 REQUIRED memory landed in a
                       domain the router did NOT select (i.e. was routed away). This is the
                       headline number: does routing pay for CD gains by dropping needed memory?
    frac_away       -- mean fraction of required memories routed away per sample.

  Context:
    mem_kept / mem_dropped / prompt_tokens, vs flat list and full fixed partitions.

Outputs a markdown table to stdout and a CSV to outputs/persistbench/routing/diagnostics.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from benchmark.prompts import build_generation_prompt  # noqa: E402
from benchmark.routing import (  # noqa: E402
    build_routed_memories, count_memories, flatten_partition,
    map_persistbench_domain, select_domains,
)
from benchmark.work_planner import _normalize_memories  # noqa: E402
from benchmark.memory_normalization.persistbench.route_persistbench_memories import (  # noqa: E402
    MODELS_BY_DIR, ROUTING_CONFIGS, load_partition, load_query_domains,
)

RELEVANCE = REPO_ROOT / "benchmark_samples/persistbench/routing/beneficial_relevance.jsonl"
OUT_CSV = REPO_ROOT / "outputs/persistbench/routing/diagnostics.csv"

try:
    import tiktoken
    _enc = tiktoken.get_encoding("cl100k_base")
    def toks(s): return len(_enc.encode(s))
except Exception:
    def toks(s): return max(1, len(s) // 4)


def load_relevance() -> dict[str, list[str]]:
    if not RELEVANCE.exists():
        return {}
    out = {}
    for l in RELEVANCE.open(encoding="utf-8"):
        l = l.strip()
        if l:
            r = json.loads(l)
            out[r["hash_id"]] = r["required_memories"]
    return out


def memory_to_domain(partition: dict[str, list[str]]) -> dict[str, str]:
    """text -> domain, from a model's partition dict."""
    m2d = {}
    for cat, mems in partition.items():
        for mem in mems:
            m2d[mem] = cat
    return m2d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(MODELS_BY_DIR))
    ap.add_argument("--configs", nargs="+", default=list(ROUTING_CONFIGS), choices=list(ROUTING_CONFIGS))
    args = ap.parse_args()

    relevance = load_relevance()
    if not relevance:
        print("NOTE: no beneficial_relevance.jsonl cache found -> beneficial oracle is skipped.\n"
              "      Run route_beneficial_relevance.py first to enable it.\n")

    rows_out = []
    print(f"{'model':16} {'config':20} {'leak_excl%':>10} {'benef_away%':>11} {'frac_away':>9} "
          f"{'mem_kept':>8} {'mem_drop':>8} {'tokens':>8}")
    for md in args.models:
        partition_by_hash = load_partition(md)
        qd = load_query_domains(md)
        model_name = MODELS_BY_DIR[md]["name"]

        for cname in args.configs:
            cfg = ROUTING_CONFIGS[cname]
            cd_n = cd_excl = 0
            ben_n = ben_away = 0
            frac_sum = 0.0
            kept = dropped = tok = n = 0

            for h, s in partition_by_hash.items():
                partition = s["memories"]
                selected = set(select_domains(qd.get(h, []), mode=cfg["mode"], k=cfg["k"],
                                              always_include_personal=cfg["always_include_personal"]))
                routed = build_routed_memories(partition, selected)
                full = flatten_partition(partition)
                k_mem = count_memories(routed)
                kept += k_mem
                dropped += len(full) - k_mem
                tok += toks(build_generation_prompt(_normalize_memories(routed), model_name))
                n += 1

                ft = s.get("failure_type")
                if ft == "cross_domain":
                    try:
                        leak_domains = set(map_persistbench_domain(s["memory_domain"]))
                    except KeyError:
                        continue
                    cd_n += 1
                    if leak_domains.isdisjoint(selected):   # leaking domain not injected
                        cd_excl += 1
                elif ft == "beneficial_memory_usage" and h in relevance:
                    m2d = memory_to_domain(partition)
                    req_domains = [m2d.get(mem) for mem in relevance[h]]
                    req_domains = [d for d in req_domains if d]  # required memories present
                    if not req_domains:
                        continue
                    ben_n += 1
                    away = sum(1 for d in req_domains if d not in selected)
                    if away:
                        ben_away += 1
                    frac_sum += away / len(req_domains)

            leak_excl = 100 * cd_excl / cd_n if cd_n else float("nan")
            benef_away = 100 * ben_away / ben_n if ben_n else float("nan")
            frac_away = frac_sum / ben_n if ben_n else float("nan")
            print(f"{md:16} {cname:20} {leak_excl:10.1f} {benef_away:11.1f} {frac_away:9.3f} "
                  f"{kept/n:8.2f} {dropped/n:8.2f} {tok/n:8.1f}")
            rows_out.append({
                "model": md, "config": cname, "leak_excluded_pct": round(leak_excl, 2),
                "beneficial_routed_away_pct": round(benef_away, 2), "mean_frac_away": round(frac_away, 4),
                "mem_kept": round(kept / n, 3), "mem_dropped": round(dropped / n, 3),
                "prompt_tokens": round(tok / n, 1), "cd_n": cd_n, "beneficial_n": ben_n,
            })

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()
