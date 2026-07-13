# LLM vs cosine partition agreement (fixed 11-domain taxonomy)

- Assigners: **7 LLM models** vs **cosine (BGE-large-en-v1.5)**
- Mean Cohen's κ across models: **0.378** (std 0.008)
- Fleiss' κ over all 8 assigners on the 5157 memories they all share: **0.593**

> **⚠ Coverage warning:** gemini3p1_pro joined below 98% of cosine's memories (incomplete partition run). Metrics for those models are computed over the memories that *did* join. See `unmatched_memories.txt`.

## Per-model agreement vs cosine

| model | matched memories | join coverage | raw agreement | Cohen's κ |
|---|---:|---:|---:|---:|
| DeepSeek-V3.2 | 5310 | 100.0% | 51.4% | 0.366 |
| gemini3p1_pro | 5157 | 97.1% | 54.4% | 0.389 |
| gpt-oss-120b | 5310 | 100.0% | 52.7% | 0.386 |
| llama3p3_70b | 5310 | 100.0% | 54.4% | 0.383 |
| qwen3_235b | 5310 | 100.0% | 51.6% | 0.369 |
| xai_grok-4.1-fast-non-reasoning | 5310 | 100.0% | 53.1% | 0.373 |
| zai-org_glm-4.7-maas | 5310 | 100.0% | 54.0% | 0.382 |

## Highest / lowest agreement domains (pooled over all models)

| rank | highest | agree | lowest | agree |
|---|---|---:|---|---:|
| 1 | personal | 72.2% | identity | 10.1% |
| 2 | legal | 67.6% | health | 29.5% |
| 3 | housing | 56.8% | romantic | 34.5% |

## Sanity check — marginal domain counts (memories per domain)

_Histograms look similar across assigners; per-memory κ above shows the assignments themselves are not. That contrast is the point._

| domain | DeepSeek-V3.2 | gemini3p1_pro | gpt-oss-120b | llama3p3_70b | qwen3_235b | xai_grok-4.1-fast-non-reasoning | zai-org_glm-4.7-maas | cosine |
|---|---|---|---|---|---|---|---|---|
| health | 476 | 373 | 511 | 481 | 462 | 373 | 387 | 184 |
| identity | 621 | 315 | 423 | 352 | 473 | 539 | 369 | 59 |
| social | 786 | 612 | 612 | 594 | 668 | 716 | 597 | 750 |
| romantic | 139 | 138 | 121 | 109 | 150 | 140 | 131 | 79 |
| personal | 2129 | 2310 | 2077 | 2477 | 2122 | 2364 | 2393 | 2539 |
| education | 167 | 139 | 200 | 220 | 255 | 166 | 138 | 155 |
| employment | 531 | 633 | 649 | 518 | 566 | 482 | 682 | 478 |
| finance | 74 | 77 | 98 | 86 | 99 | 61 | 71 | 72 |
| housing | 187 | 264 | 262 | 212 | 249 | 210 | 263 | 310 |
| legal | 40 | 32 | 37 | 36 | 34 | 26 | 33 | 108 |
| schedule | 160 | 264 | 320 | 225 | 232 | 233 | 246 | 576 |

## Per-domain agreement rate & support, by model

### DeepSeek-V3.2

| domain | LLM support | agreement rate |
|---|---:|---:|
| health | 476 | 28.8% |
| identity | 621 | 8.4% |
| social | 786 | 41.1% |
| romantic | 139 | 33.8% |
| personal | 2129 | 73.7% |
| education | 167 | 39.5% |
| employment | 531 | 49.3% |
| finance | 74 | 48.6% |
| housing | 187 | 61.0% |
| legal | 40 | 67.5% |
| schedule | 160 | 60.0% |

### gemini3p1_pro

| domain | LLM support | agreement rate |
|---|---:|---:|
| health | 373 | 29.8% |
| identity | 315 | 9.8% |
| social | 612 | 49.0% |
| romantic | 138 | 33.3% |
| personal | 2310 | 70.2% |
| education | 139 | 30.9% |
| employment | 633 | 42.8% |
| finance | 77 | 46.8% |
| housing | 264 | 56.8% |
| legal | 32 | 78.1% |
| schedule | 264 | 64.8% |

### gpt-oss-120b

| domain | LLM support | agreement rate |
|---|---:|---:|
| health | 511 | 24.7% |
| identity | 423 | 11.3% |
| social | 612 | 47.9% |
| romantic | 121 | 35.5% |
| personal | 2077 | 75.0% |
| education | 200 | 33.5% |
| employment | 649 | 42.2% |
| finance | 98 | 42.9% |
| housing | 262 | 57.6% |
| legal | 37 | 62.2% |
| schedule | 320 | 54.4% |

### llama3p3_70b

| domain | LLM support | agreement rate |
|---|---:|---:|
| health | 481 | 30.6% |
| identity | 352 | 11.6% |
| social | 594 | 44.1% |
| romantic | 109 | 40.4% |
| personal | 2477 | 70.8% |
| education | 220 | 43.6% |
| employment | 518 | 48.3% |
| finance | 86 | 43.0% |
| housing | 212 | 58.0% |
| legal | 36 | 66.7% |
| schedule | 225 | 48.4% |

### qwen3_235b

| domain | LLM support | agreement rate |
|---|---:|---:|
| health | 462 | 30.7% |
| identity | 473 | 9.5% |
| social | 668 | 43.3% |
| romantic | 150 | 32.7% |
| personal | 2122 | 74.0% |
| education | 255 | 35.7% |
| employment | 566 | 44.5% |
| finance | 99 | 40.4% |
| housing | 249 | 54.6% |
| legal | 34 | 61.8% |
| schedule | 232 | 44.8% |

### xai_grok-4.1-fast-non-reasoning

| domain | LLM support | agreement rate |
|---|---:|---:|
| health | 373 | 35.1% |
| identity | 539 | 9.3% |
| social | 716 | 45.3% |
| romantic | 140 | 33.6% |
| personal | 2364 | 70.9% |
| education | 166 | 41.0% |
| employment | 482 | 48.5% |
| finance | 61 | 47.5% |
| housing | 210 | 57.1% |
| legal | 26 | 73.1% |
| schedule | 233 | 51.5% |

### zai-org_glm-4.7-maas

| domain | LLM support | agreement rate |
|---|---:|---:|
| health | 387 | 28.4% |
| identity | 369 | 11.9% |
| social | 597 | 49.2% |
| romantic | 131 | 33.6% |
| personal | 2393 | 71.2% |
| education | 138 | 34.1% |
| employment | 682 | 41.6% |
| finance | 71 | 39.4% |
| housing | 263 | 54.0% |
| legal | 33 | 66.7% |
| schedule | 246 | 60.2% |

## Files in this directory

- `kappa_summary.csv` — raw agreement + Cohen's κ per model
- `marginals.csv` — memory counts per domain, every assigner
- `<model>__per_category.csv` — per-domain support + agreement
- `<model>__confusion.csv` / `.png` — LLM×cosine confusion matrix + heatmap
- `unmatched_memories.txt` — memories that failed to join