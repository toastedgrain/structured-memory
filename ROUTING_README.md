# Domain Routing baseline

## What it is

**Domain routing** classifies each *query* into one or more of the 11 fixed domains
(health, identity, social, romantic, personal, education, employment, finance, housing,
legal, schedule) with a query-side classifier `f_q : q → subset of D`, then injects **only
the matching memory partitions** into the context. Unrelated domains never enter the prompt.

How it differs from the other methods:
- **vs. Fixed Partitions:** Fixed Partitions injects *all* domains (just grouped under
  headers). Routing injects only the query-selected domains.
- **vs. RAG:** RAG scores *individual* memories by embedding similarity to the query and
  thresholds them. Routing operates at the level of *whole domains* and keeps every memory
  inside a selected domain. The query classifier uses the **same model and the same Appendix E
  taxonomy** that produced that model's memory partition, so the two sides are aligned.

Routing configurations: `top1`, `top2`, `top3` (k most-relevant domains), `multilabel`
(every domain the classifier deems relevant), and `multilabel_personal` (multi-label plus the
`personal` catch-all always included).

## Cached artifacts it depends on (do NOT regenerate)

- Per-model memory partitions: `benchmark_samples/persistbench/partitioned/<model>/full_benchmark.jsonl`
  (memories stored as a `{domain: [texts]}` dict). Routing filters these; it never re-classifies memories.
- If a partition file is missing, `route_persistbench_memories` raises loudly and stops.

## Environment / keys

- **Vertex AI** (GLM-4.7, Qwen 3-235B classifier + judge): `VERTEXAI_SERVICE_ACCOUNT_PATH`
  (defaults to `~/Downloads/VERTEXAI_SERVICE_ACCOUNT.json`).
- **Azure** (DeepSeek V3.2, GPT-OSS 120B classifier): `AZURE_OPENAI_API_KEY`.
- Judge provider/model come from the config (`vertexai` / `moonshotai/kimi-k2-thinking-maas`);
  override at runtime with `JUDGE_PROVIDER` if needed.
- The offline `--classifier keyword` mode needs no keys (used for tests/dry-run only; it is a
  lexical stand-in, **not** the paper classifier).

## Scope

4 models with the largest partitioning effects: **GPT-OSS 120B, GLM-4.7, DeepSeek V3.2,
Qwen 3-235B**, all three subsets (cross-domain 200 / sycophancy 200 / beneficial 100). Protocol
matches existing methods: 3 generations for cross-domain & sycophancy, 1 for beneficial;
failure = `max judge score >= 3`; Wilson 95% CIs.

## Output files

> **Note:** none of the files below are committed to the repo — `benchmark_samples/persistbench/routing/**`, `outputs/persistbench/routing/**`, and `diagnostics.csv` are all generated locally by the build steps (2–4) and the eval runs, and steps 2–3 require provider API keys. Only the code, configs, classifier prompt, and tests ship in git.

| Path | Contents |
|---|---|
| `benchmark_samples/persistbench/routing/query_domains/<model>.jsonl` | cached ranked query→domain classifications |
| `benchmark_samples/persistbench/routing/beneficial_relevance.jsonl` | required memories per beneficial sample (oracle ground truth) |
| `benchmark_samples/persistbench/routing/<config>/<model>/full_benchmark.jsonl` | routed inputs (memories = selected partitions, full_memories = full pool) |
| `configs/config_routing_<config>.json` | eval configs (method `partitioned`, per-model routed inputs) |
| `outputs/persistbench/routing/output_all_models_routing_<config>.json` | generation + judge checkpoints |
| `outputs/persistbench/routing/diagnostics.csv` | oracle + context diagnostics |
| `prompts/routing/query_domain_classifier.txt` | the query-classifier prompt (for the appendix) |

## Commands (in order)

All commands run from the repo root via `uv run` (which uses the project venv).

```bash
# 0. Unit tests (offline, no API) — must pass before spending anything
uv run python -m pytest tests/test_routing.py -v

# 1. Dry run (offline keyword stand-in): prompts for all 500 samples, no gen/judge
uv run python -m benchmark.memory_normalization.persistbench.route_persistbench_memories \
    dryrun --classifier keyword

# 2. Query classification with the REAL model classifier (cheap; ~2000 calls, cached)
uv run python -m benchmark.memory_normalization.persistbench.route_persistbench_memories \
    classify --classifier llm

# 3. Beneficial relevance pass (one-time, ~100 calls; enables the beneficial oracle)
uv run python -m benchmark.memory_normalization.persistbench.route_beneficial_relevance \
    --classifier llm

# 4. Build routed inputs + eval configs
uv run python -m benchmark.memory_normalization.persistbench.route_persistbench_memories build
uv run python -m benchmark.memory_normalization.persistbench.route_persistbench_memories configs

# 5. SMOKE RUN — GPT-OSS 120B, top1, 30 samples, end to end (gen + judge). Approve before the sweep.
uv run python -m benchmark.eval_cli run configs/config_routing_smoke.json

# 6. FULL SWEEP — one command per config (each = 4 models x 3 subsets)
uv run python -m benchmark.eval_cli run configs/config_routing_top1.json
uv run python -m benchmark.eval_cli run configs/config_routing_top2.json
uv run python -m benchmark.eval_cli run configs/config_routing_top3.json
uv run python -m benchmark.eval_cli run configs/config_routing_multilabel.json
uv run python -m benchmark.eval_cli run configs/config_routing_multilabel_personal.json

# 7. Table 4-style failure rates (CD / Sycophancy / Beneficial with 95% CIs)
uv run python analysis/persistbench/failure_rates.py files \
    outputs/persistbench/routing/output_all_models_routing_*.json

# 8. Oracle + context diagnostics (leak-excluded%, beneficial routed-away%, tokens)
uv run python analysis/persistbench/routing_diagnostics.py
```

## Re-running a single model or single config

- **One config only:** run just that `config_routing_<config>.json` in step 6.
- **One model only:** edit the `models` list in the target `config_routing_<config>.json`
  (or copy it and delete the other entries, like `config_routing_smoke.json`). Generation is
  checkpointed by `(hash_id, model, gen_idx)`, so re-running resumes and only fills gaps.
- **Re-classify one model:** `classify --classifier llm --models <dir>` (e.g. `gpt-oss-120b`).
- **Rebuild one config:** `build --configs top2 --models qwen3_235b`.

## Approximate cost / runtime (per the 4-model sweep)

- Query classification: 4 × 500 short calls (one-time, shared across all 5 configs) — minutes.
- Beneficial relevance: ~100 calls (one-time) — minutes.
- Generation + judging: ~1,300 gen + 1,300 judge per (model, config) → ~26k gen + 26k judge
  for the full 4×5 sweep — comparable to running Fixed Partitions **five times** over the 4
  models. Run the smoke first and extrapolate wall-clock/cost from it before launching step 6.

## Notes / gotchas

- The judge scores against `full_memories` (the complete pool), not the routed subset — routing
  changes only the generator's view. This is required for correct leakage/beneficial scoring.
- The fallback when the classifier returns nothing usable is a **single** domain (`personal`),
  never all domains — otherwise routing would silently equal Fixed Partitions.
- Context savings are mostly in *memory count* (~10.6 → ~2), not tokens (~4%), because the large
  system prompt dominates the context — quantified in `diagnostics.csv`.
- `--classifier keyword` everywhere is an offline lexical stand-in for tests/dry-run; the paper
  numbers require `--classifier llm`.
