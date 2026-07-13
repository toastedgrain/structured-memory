#!/usr/bin/env python3
"""Side-by-side figure: 'similar category sizes, disagreeing assignments'.

Panel A — share of memories each method files in each domain (the marginals that
           look alike).
Panel B — per-memory agreement between the LLM and cosine on the same memories
           (the reality the marginals hide).

Domains are sorted by agreement (descending). Recomputed from disk each run.
Output: partition_agreement/agreement_figure.png
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent
PART = REPO_ROOT / "benchmark_samples" / "persistbench" / "partitioned"
OUT = REPO_ROOT / "partition_agreement" / "agreement_figure.png"

CATS = ["health", "identity", "social", "romantic", "personal", "education",
        "employment", "finance", "housing", "legal", "schedule"]
MODELS = ["DeepSeek-V3.2", "gemini3p1_pro", "gpt-oss-120b", "llama3p3_70b",
          "qwen3_235b", "xai_grok-4.1-fast-non-reasoning", "zai-org_glm-4.7-maas"]

# ── palette (validated: blue↔orange ΔE 96.7 light) ────────────────────────────
C_LLM   = "#2a78d6"   # categorical slot 1 (blue)
C_COS   = "#eb6834"   # categorical slot 8 (orange)
C_AGREE = "#1baf7a"   # categorical slot 2 (aqua) — relieved by direct % labels
INK     = "#0b0b0b"
INK2    = "#52514e"
MUTED   = "#898781"
GRID    = "#e1e0d9"
SURFACE = "#fcfcfb"


def load(p):
    d = {}
    for ln in open(p, encoding="utf-8"):
        ln = ln.strip()
        if ln:
            s = json.loads(ln)
            d[s["hash_id"]] = s
    return d


def keyed(s):
    out, seen = {}, Counter()
    for c in CATS:
        for t in s["memories"].get(c, []):
            i = seen[t]; seen[t] += 1
            out[(t, i)] = c
    return out


def compute():
    cos = load(PART / "cos_similarity" / "full_benchmark.jsonl")
    sup, agr = Counter(), Counter()
    llm_tot = Counter()
    for m in MODELS:
        llm = load(PART / m / "full_benchmark.jsonl")
        for h in set(llm) & set(cos):
            lk, ck = keyed(llm[h]), keyed(cos[h])
            for k in lk.keys() & ck.keys():
                sup[lk[k]] += 1
                if lk[k] == ck[k]:
                    agr[lk[k]] += 1
        for h in llm:
            for c in CATS:
                llm_tot[c] += len(llm[h]["memories"].get(c, []))
    cos_tot = Counter()
    for h in cos:
        for c in CATS:
            cos_tot[c] += len(cos[h]["memories"].get(c, []))

    n_llm = sum(llm_tot.values()); n_cos = sum(cos_tot.values())
    rows = []
    for c in CATS:
        rows.append({
            "domain": c,
            "llm_pct": 100 * llm_tot[c] / n_llm,
            "cos_pct": 100 * cos_tot[c] / n_cos,
            "agree": 100 * agr[c] / sup[c] if sup[c] else np.nan,
        })
    overall = 100 * sum(agr.values()) / sum(sup.values())
    rows.sort(key=lambda r: r["agree"], reverse=True)
    return rows, overall


def main():
    rows, overall = compute()
    domains = [r["domain"] for r in rows]
    llm_pct = np.array([r["llm_pct"] for r in rows])
    cos_pct = np.array([r["cos_pct"] for r in rows])
    agree = np.array([r["agree"] for r in rows])
    y = np.arange(len(domains))
    h = 0.38

    plt.rcParams.update({
        "font.family": ["DejaVu Sans"], "font.size": 10,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    })
    fig, (axL, axR) = plt.subplots(
        1, 2, sharey=True, figsize=(11, 6.4),
        gridspec_kw={"wspace": 0.06, "width_ratios": [1.15, 1]},
    )

    # ── Panel A: marginal shares (grouped bars) ───────────────────────────────
    axL.barh(y + h/2 + 0.02, llm_pct, height=h, color=C_LLM, label="LLM (avg of 7)", zorder=3)
    axL.barh(y - h/2 - 0.02, cos_pct, height=h, color=C_COS, label="Cosine", zorder=3)
    axL.set_xlabel("Share of all memories (%)", color=INK2, fontsize=9.5)
    axL.set_title("A.  Category sizes look alike", color=INK, fontsize=11.5,
                  fontweight="bold", loc="left", pad=10)
    axL.set_yticks(y)
    axL.set_yticklabels(domains, color=INK, fontsize=10)
    axL.invert_yaxis()
    axL.legend(loc="lower right", frameon=False, fontsize=9.5, handlelength=1.1)
    axL.set_xlim(0, max(llm_pct.max(), cos_pct.max()) * 1.12)

    # ── Panel B: per-memory agreement ─────────────────────────────────────────
    axR.barh(y, agree, height=0.64, color=C_AGREE, zorder=3)
    axR.axvline(overall, color=MUTED, ls="--", lw=1.2, zorder=2)
    axR.text(overall, len(domains) - 0.35, f" overall {overall:.0f}%",
             color=INK2, fontsize=8.5, va="center", ha="left")
    for yi, v in zip(y, agree):
        axR.text(v + 1.5, yi, f"{v:.0f}%", va="center", ha="left",
                 color=INK, fontsize=9)
    axR.set_xlabel("Memories filed in the same domain as cosine (%)", color=INK2, fontsize=9.5)
    axR.set_title("B.  …but the same memories go elsewhere", color=INK, fontsize=11.5,
                  fontweight="bold", loc="left", pad=10)
    axR.set_xlim(0, 100)

    # ── shared chrome ─────────────────────────────────────────────────────────
    for ax in (axL, axR):
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=MUTED, length=0)
        ax.tick_params(axis="y", labelcolor=INK)

    fig.suptitle(
        "Same benchmark, two partitioning methods: similar histograms, different assignments",
        color=INK, fontsize=13, fontweight="bold", x=0.5, y=0.99)
    fig.text(0.5, 0.945,
             "5,310 memories · 7 LLMs vs cosine (BGE-large) · mean Cohen's κ = 0.38 · domains sorted by agreement",
             color=INK2, fontsize=9.5, ha="center")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    print(f"Wrote {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
