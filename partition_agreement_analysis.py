#!/usr/bin/env python3
"""Per-memory agreement between LLM and cosine-similarity partition assignments.

Both pipelines assign each of a user's memories to exactly one of 11 fixed domains
(health, identity, social, romantic, personal, education, employment, finance,
housing, legal, schedule). This script joins the two sets of assignments at the
level of individual memories and reports how much they actually agree — not just
whether their category histograms look similar.

Scope: FIXED-taxonomy partitions only. The dynamic/custom-category variant
(benchmark_samples/persistbench/partitioned_custom_categories/) and the 2-level
tree (benchmark_samples/persistbench/tree/) are NOT read.

Inputs (read-only, never modified):
  benchmark_samples/persistbench/partitioned/cos_similarity/full_benchmark.jsonl   (cosine)
  benchmark_samples/persistbench/partitioned/<model>/full_benchmark.jsonl          (7 LLMs)

Outputs (written to ./partition_agreement/):
  summary.md                      pasteable summary table
  <model>__per_category.csv       per-domain agreement + support, per model
  <model>__confusion.csv          LLM-domain x cosine-domain confusion counts
  <model>__confusion.png          rendered heatmap
  marginals.csv                   memory counts per domain, every assigner side by side
  kappa_summary.csv               raw agreement + Cohen's kappa per model
  unmatched_memories.txt          memories that failed to join (for inspection)

Run:  uv run python partition_agreement_analysis.py
"""

from __future__ import annotations

import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

import matplotlib
matplotlib.use("Agg")  # headless; no display needed
import matplotlib.pyplot as plt

# ── CONFIG ────────────────────────────────────────────────────────────────────
REPO_ROOT       = Path(__file__).resolve().parent
PARTITIONED_DIR = REPO_ROOT / "benchmark_samples" / "persistbench" / "partitioned"
COSINE_DIR      = "cos_similarity"          # the cosine baseline lives here
DATA_FILE       = "full_benchmark.jsonl"    # the fixed-taxonomy file in every dir
OUTPUT_DIR      = REPO_ROOT / "partition_agreement"

# The 11 fixed domains, in a single canonical order used for every matrix/table.
CATEGORIES = [
    "health", "identity", "social", "romantic", "personal", "education",
    "employment", "finance", "housing", "legal", "schedule",
]
CAT_SET = set(CATEGORIES)

COVERAGE_WARN_THRESHOLD = 0.98  # below this, shout about it
# ──────────────────────────────────────────────────────────────────────────────


def normalize(text: str) -> str:
    """Strip, collapse internal whitespace, NFKC-normalize unicode."""
    return unicodedata.normalize("NFKC", " ".join(text.split()))


def discover_llm_models() -> list[str]:
    """Every subdir of partitioned/ that holds a full_benchmark.jsonl, minus cosine.

    This is exactly how 'fixed only' is identified: the custom-category and tree
    variants live in DIFFERENT top-level directories, so they can never appear here.
    An empty dir (e.g. gemini3_pro/, which has no file) is skipped automatically.
    """
    models = []
    for sub in sorted(PARTITIONED_DIR.iterdir()):
        if not sub.is_dir() or sub.name == COSINE_DIR:
            continue
        if (sub / DATA_FILE).exists():
            models.append(sub.name)
    return models


def load_samples(path: Path) -> dict[str, dict]:
    """hash_id -> sample dict. JSONL, tolerant of a missing trailing newline."""
    out: dict[str, dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            s = json.loads(line)
            out[s["hash_id"]] = s
    return out


def keyed_memories(sample: dict) -> tuple[dict[tuple[str, int], tuple[str, str]], int]:
    """Flatten a sample's {domain: [texts]} into occurrence-indexed memory records.

    Returns ({(norm_text, occurrence_i): (domain, raw_text)}, n_duplicate_texts).

    Duplicates within a sample are handled *by position*: the k-th occurrence of a
    text on one side joins to the k-th occurrence on the other. n_duplicate_texts
    counts how many records share a text with an earlier record in this sample.
    """
    seen: Counter = Counter()
    out: dict[tuple[str, int], tuple[str, str]] = {}
    dup = 0
    for cat in CATEGORIES:
        for raw in sample["memories"].get(cat, []):
            n = normalize(raw)
            occ = seen[n]
            if occ > 0:
                dup += 1
            seen[n] += 1
            out[(n, occ)] = (cat, raw)
    return out, dup


def build_joined(
    llm_samples: dict[str, dict],
    cos_samples: dict[str, dict],
    model: str,
) -> tuple[list[str], list[str], dict]:
    """Join one LLM model against cosine at the per-memory level.

    Returns (llm_labels, cos_labels, stats) where the two label lists are aligned
    over the matched memories. `stats` carries coverage + unmatched records.
    """
    shared = set(llm_samples) & set(cos_samples)
    llm_labels: list[str] = []
    cos_labels: list[str] = []
    unmatched_only_llm: list[tuple[str, str]] = []   # (hash_id, raw_text)
    unmatched_only_cos: list[tuple[str, str]] = []
    dup_samples = 0
    total_llm_mem = 0
    total_cos_mem = 0

    for h in shared:
        lk, ldup = keyed_memories(llm_samples[h])
        ck, cdup = keyed_memories(cos_samples[h])
        if ldup or cdup:
            dup_samples += 1
        total_llm_mem += len(lk)
        total_cos_mem += len(ck)

        for key in lk.keys() & ck.keys():
            llm_labels.append(lk[key][0])
            cos_labels.append(ck[key][0])
        for key in lk.keys() - ck.keys():
            unmatched_only_llm.append((h, lk[key][1]))
        for key in ck.keys() - lk.keys():
            unmatched_only_cos.append((h, ck[key][1]))

    # Memories in samples that exist in cosine but are missing from this model
    # (or vice-versa) — a whole-sample gap, distinct from a within-sample mismatch.
    llm_only_samples = set(llm_samples) - set(cos_samples)
    cos_only_samples = set(cos_samples) - set(llm_samples)
    for h in cos_only_samples:
        for (_, raw) in keyed_memories(cos_samples[h])[0].values():
            unmatched_only_cos.append((h, raw))
    for h in llm_only_samples:
        for (_, raw) in keyed_memories(llm_samples[h])[0].values():
            unmatched_only_llm.append((h, raw))

    matched = len(llm_labels)
    cos_total = matched + len(unmatched_only_cos)
    coverage = matched / cos_total if cos_total else 0.0
    stats = {
        "model": model,
        "shared_samples": len(shared),
        "llm_samples": len(llm_samples),
        "cos_samples": len(cos_samples),
        "matched_memories": matched,
        "only_in_llm": len(unmatched_only_llm),
        "only_in_cos": len(unmatched_only_cos),
        "dup_samples": dup_samples,
        "coverage_vs_cos": coverage,
        "unmatched_only_llm": unmatched_only_llm,
        "unmatched_only_cos": unmatched_only_cos,
    }
    return llm_labels, cos_labels, stats


def per_category_table(llm_labels, cos_labels) -> pd.DataFrame:
    """For each domain the LLM used: support and agreement rate with cosine."""
    llm = np.array(llm_labels)
    cos = np.array(cos_labels)
    rows = []
    for cat in CATEGORIES:
        mask = llm == cat
        support = int(mask.sum())
        agree = float((cos[mask] == cat).mean()) if support else float("nan")
        rows.append({"domain": cat, "llm_support": support, "agreement_rate": agree})
    return pd.DataFrame(rows)


def save_confusion(llm_labels, cos_labels, model: str) -> pd.DataFrame:
    """Confusion matrix (rows = LLM domain, cols = cosine domain), CSV + heatmap."""
    cm = confusion_matrix(llm_labels, cos_labels, labels=CATEGORIES)
    df = pd.DataFrame(cm, index=CATEGORIES, columns=CATEGORIES)
    df.to_csv(OUTPUT_DIR / f"{model}__confusion.csv")

    # Heatmap: annotate raw counts, colour by row-normalized share so off-diagonal
    # structure is visible even when the diagonal dominates.
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(norm, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(CATEGORIES)))
    ax.set_yticks(range(len(CATEGORIES)))
    ax.set_xticklabels(CATEGORIES, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(CATEGORIES, fontsize=8)
    ax.set_xlabel("cosine domain")
    ax.set_ylabel("LLM domain")
    ax.set_title(f"{model}: LLM vs cosine\n(cell = memory count; colour = row share)", fontsize=10)
    for i in range(len(CATEGORIES)):
        for j in range(len(CATEGORIES)):
            v = cm[i, j]
            if v:
                ax.text(j, i, str(v), ha="center", va="center",
                        color="white" if norm[i, j] < 0.5 else "black", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="row-normalized share")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{model}__confusion.png", dpi=150)
    plt.close(fig)
    return df


def fleiss_kappa(assign_by_item: list[dict[str, str]]) -> tuple[float, int]:
    """Fleiss' kappa over items each rated by the SAME set of assigners.

    assign_by_item: list where each element maps assigner_name -> domain for one item.
    Only items rated by all assigners are used. Returns (kappa, n_items).
    """
    if not assign_by_item:
        return float("nan"), 0
    n_raters = len(assign_by_item[0])
    cat_index = {c: k for k, c in enumerate(CATEGORIES)}

    counts = []
    for item in assign_by_item:
        row = [0] * len(CATEGORIES)
        for domain in item.values():
            row[cat_index[domain]] += 1
        counts.append(row)
    counts = np.array(counts, dtype=float)          # (N items, 11)
    N = counts.shape[0]

    # P_i: agreement within each item
    P_i = (counts ** 2).sum(axis=1) - n_raters
    P_i = P_i / (n_raters * (n_raters - 1))
    P_bar = P_i.mean()

    # P_e: expected agreement from category marginals
    p_j = counts.sum(axis=0) / (N * n_raters)
    P_e = (p_j ** 2).sum()

    kappa = (P_bar - P_e) / (1 - P_e) if (1 - P_e) != 0 else float("nan")
    return float(kappa), N


def main() -> None:
    if not PARTITIONED_DIR.exists():
        sys.exit(f"ERROR: partition dir not found: {PARTITIONED_DIR}")
    cos_path = PARTITIONED_DIR / COSINE_DIR / DATA_FILE
    if not cos_path.exists():
        sys.exit(f"ERROR: cosine file not found: {cos_path}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    models = discover_llm_models()
    if not models:
        sys.exit(f"ERROR: no LLM model dirs with {DATA_FILE} under {PARTITIONED_DIR}")

    print(f"Cosine baseline : {cos_path.relative_to(REPO_ROOT)}")
    print(f"LLM models ({len(models)}) : {', '.join(models)}\n")

    cos_samples = load_samples(cos_path)

    # ── per-model join + agreement ────────────────────────────────────────────
    kappa_rows = []
    per_cat_frames: dict[str, pd.DataFrame] = {}
    joined_labels: dict[str, tuple[list[str], list[str]]] = {}
    all_stats = []
    unmatched_lines: list[str] = []
    low_coverage: list[str] = []

    for model in models:
        llm_samples = load_samples(PARTITIONED_DIR / model / DATA_FILE)
        llm_labels, cos_labels, stats = build_joined(llm_samples, cos_samples, model)
        all_stats.append(stats)
        joined_labels[model] = (llm_labels, cos_labels)

        cov = stats["coverage_vs_cos"]
        flag = "  <-- BELOW THRESHOLD" if cov < COVERAGE_WARN_THRESHOLD else ""
        if cov < COVERAGE_WARN_THRESHOLD:
            low_coverage.append(model)
        print(f"[{model}]")
        print(f"    shared samples : {stats['shared_samples']} "
              f"(llm={stats['llm_samples']}, cos={stats['cos_samples']})")
        print(f"    matched memories: {stats['matched_memories']:>5} | "
              f"only-in-LLM: {stats['only_in_llm']} | only-in-cosine: {stats['only_in_cos']}")
        print(f"    join coverage vs cosine: {cov*100:.2f}%{flag}")
        if stats["dup_samples"]:
            print(f"    !! {stats['dup_samples']} sample(s) had duplicate memory text "
                  f"(joined by position within sample)")

        raw_agree = float(np.mean(np.array(llm_labels) == np.array(cos_labels)))
        kappa = cohen_kappa_score(llm_labels, cos_labels, labels=CATEGORIES)
        kappa_rows.append({"model": model, "matched_memories": len(llm_labels),
                           "raw_agreement": raw_agree, "cohen_kappa": kappa,
                           "coverage_vs_cos": cov})
        print(f"    raw agreement: {raw_agree*100:.2f}%   Cohen's kappa: {kappa:.3f}\n")

        pc = per_category_table(llm_labels, cos_labels)
        pc.to_csv(OUTPUT_DIR / f"{model}__per_category.csv", index=False)
        per_cat_frames[model] = pc
        save_confusion(llm_labels, cos_labels, model)

        for h, raw in stats["unmatched_only_llm"]:
            unmatched_lines.append(f"{model}\tONLY_IN_LLM\t{h}\t{raw}")
        for h, raw in stats["unmatched_only_cos"]:
            unmatched_lines.append(f"{model}\tONLY_IN_COSINE\t{h}\t{raw}")

    kappa_df = pd.DataFrame(kappa_rows)
    kappa_df.to_csv(OUTPUT_DIR / "kappa_summary.csv", index=False)

    # ── unmatched dump ────────────────────────────────────────────────────────
    with open(OUTPUT_DIR / "unmatched_memories.txt", "w", encoding="utf-8") as f:
        f.write("model\treason\thash_id\tmemory_text\n")
        f.write("\n".join(unmatched_lines))
        if unmatched_lines:
            f.write("\n")

    # ── marginals: memory counts per domain, every assigner side by side ──────
    marginal: dict[str, dict[str, int]] = {}
    for model in models:
        llm_labels, _ = joined_labels[model]
        marginal[model] = Counter(llm_labels)
    # cosine marginal over the union of all matched memories it participated in:
    # use the full cosine set restricted to samples shared with any model is messy;
    # report cosine over ALL its memories (its own complete assignment).
    cos_full = []
    for s in cos_samples.values():
        recs, _ = keyed_memories(s)
        cos_full += [cat for cat, _ in recs.values()]
    marginal["cosine"] = Counter(cos_full)

    marg_df = pd.DataFrame(
        {name: [marginal[name].get(c, 0) for c in CATEGORIES]
         for name in list(models) + ["cosine"]},
        index=CATEGORIES,
    )
    marg_df.to_csv(OUTPUT_DIR / "marginals.csv")

    # ── aggregate kappa across models ─────────────────────────────────────────
    kappas = kappa_df["cohen_kappa"].to_numpy()
    mean_k, std_k = float(kappas.mean()), float(kappas.std(ddof=0))

    # ── Fleiss' kappa over all 8 assigners on items they all share ────────────
    # Build per-memory assignments keyed by (hash_id, norm_text, occ) across every
    # assigner; keep only memories present in ALL 8 (7 LLMs + cosine).
    def keyed_full(samples):
        out = {}
        for h, s in samples.items():
            recs, _ = keyed_memories(s)
            for (n, occ), (cat, _) in recs.items():
                out[(h, n, occ)] = cat
        return out

    assigner_maps = {"cosine": keyed_full(cos_samples)}
    for model in models:
        assigner_maps[model] = keyed_full(load_samples(PARTITIONED_DIR / model / DATA_FILE))

    common_keys = set.intersection(*(set(m) for m in assigner_maps.values()))
    fleiss_items = [{a: assigner_maps[a][k] for a in assigner_maps} for k in common_keys]
    fleiss_k, fleiss_n = fleiss_kappa(fleiss_items)

    # ── aggregate per-category agreement across all models (for headline) ─────
    pooled_support: Counter = Counter()
    pooled_agree: Counter = Counter()
    for model in models:
        llm_labels, cos_labels = joined_labels[model]
        llm = np.array(llm_labels)
        cos = np.array(cos_labels)
        for cat in CATEGORIES:
            mask = llm == cat
            pooled_support[cat] += int(mask.sum())
            pooled_agree[cat] += int((cos[mask] == cat).sum())
    cat_agreement = {
        c: (pooled_agree[c] / pooled_support[c] if pooled_support[c] else float("nan"))
        for c in CATEGORIES
    }
    ranked = sorted(CATEGORIES, key=lambda c: cat_agreement[c], reverse=True)
    top3 = ranked[:3]
    bottom3 = ranked[-3:][::-1]

    # ── summary.md ────────────────────────────────────────────────────────────
    write_summary_md(models, kappa_df, marg_df, per_cat_frames, mean_k, std_k,
                     fleiss_k, fleiss_n, cat_agreement, top3, bottom3,
                     all_stats, low_coverage)

    # ── headline to stdout ────────────────────────────────────────────────────
    print("=" * 72)
    print("HEADLINE")
    print("=" * 72)
    print(f"Mean Cohen's kappa across {len(models)} models : {mean_k:.3f}  (std {std_k:.3f})")
    print(f"Fleiss' kappa (8 assigners, {fleiss_n} shared memories) : {fleiss_k:.3f}")
    print("\nHighest-agreement domains (LLM->cosine, pooled over models):")
    for c in top3:
        print(f"    {c:11} {cat_agreement[c]*100:5.1f}%  (support {pooled_support[c]})")
    print("Lowest-agreement domains:")
    for c in bottom3:
        print(f"    {c:11} {cat_agreement[c]*100:5.1f}%  (support {pooled_support[c]})")
    if low_coverage:
        print(f"\n!! COVERAGE WARNING: {', '.join(low_coverage)} joined below "
              f"{COVERAGE_WARN_THRESHOLD*100:.0f}% of cosine memories — see summary.md / "
              f"unmatched_memories.txt")
    print(f"\nAll artifacts written to: {OUTPUT_DIR.relative_to(REPO_ROOT)}/")


def write_summary_md(models, kappa_df, marg_df, per_cat_frames, mean_k, std_k,
                     fleiss_k, fleiss_n, cat_agreement, top3, bottom3,
                     all_stats, low_coverage) -> None:
    L = []
    L.append("# LLM vs cosine partition agreement (fixed 11-domain taxonomy)\n")
    L.append(f"- Assigners: **{len(models)} LLM models** vs **cosine (BGE-large-en-v1.5)**")
    L.append(f"- Mean Cohen's κ across models: **{mean_k:.3f}** (std {std_k:.3f})")
    L.append(f"- Fleiss' κ over all {len(models)+1} assigners on the "
             f"{fleiss_n} memories they all share: **{fleiss_k:.3f}**\n")

    if low_coverage:
        L.append(f"> **⚠ Coverage warning:** {', '.join(low_coverage)} joined below "
                 f"98% of cosine's memories (incomplete partition run). Metrics for those "
                 f"models are computed over the memories that *did* join. See "
                 f"`unmatched_memories.txt`.\n")

    # Per-model table
    L.append("## Per-model agreement vs cosine\n")
    L.append("| model | matched memories | join coverage | raw agreement | Cohen's κ |")
    L.append("|---|---:|---:|---:|---:|")
    for _, r in kappa_df.iterrows():
        L.append(f"| {r['model']} | {int(r['matched_memories'])} | "
                 f"{r['coverage_vs_cos']*100:.1f}% | {r['raw_agreement']*100:.1f}% | "
                 f"{r['cohen_kappa']:.3f} |")
    L.append("")

    # Headline categories
    L.append("## Highest / lowest agreement domains (pooled over all models)\n")
    L.append("| rank | highest | agree | lowest | agree |")
    L.append("|---|---|---:|---|---:|")
    for i in range(3):
        hi, lo = top3[i], bottom3[i]
        L.append(f"| {i+1} | {hi} | {cat_agreement[hi]*100:.1f}% | "
                 f"{lo} | {cat_agreement[lo]*100:.1f}% |")
    L.append("")

    # The sanity-check contrast: marginals side by side
    L.append("## Sanity check — marginal domain counts (memories per domain)\n")
    L.append("_Histograms look similar across assigners; per-memory κ above shows the "
             "assignments themselves are not. That contrast is the point._\n")
    header = "| domain | " + " | ".join(list(models) + ["cosine"]) + " |"
    L.append(header)
    L.append("|" + "---|" * (len(models) + 2))
    for cat in CATEGORIES:
        cells = " | ".join(str(int(marg_df.loc[cat, name])) for name in list(models) + ["cosine"])
        L.append(f"| {cat} | {cells} |")
    L.append("")

    # Per-model per-category detail
    L.append("## Per-domain agreement rate & support, by model\n")
    for model in models:
        pc = per_cat_frames[model]
        L.append(f"### {model}\n")
        L.append("| domain | LLM support | agreement rate |")
        L.append("|---|---:|---:|")
        for _, r in pc.iterrows():
            ar = "n/a" if pd.isna(r["agreement_rate"]) else f"{r['agreement_rate']*100:.1f}%"
            L.append(f"| {r['domain']} | {int(r['llm_support'])} | {ar} |")
        L.append("")

    L.append("## Files in this directory\n")
    L.append("- `kappa_summary.csv` — raw agreement + Cohen's κ per model")
    L.append("- `marginals.csv` — memory counts per domain, every assigner")
    L.append("- `<model>__per_category.csv` — per-domain support + agreement")
    L.append("- `<model>__confusion.csv` / `.png` — LLM×cosine confusion matrix + heatmap")
    L.append("- `unmatched_memories.txt` — memories that failed to join")

    (OUTPUT_DIR / "summary.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
