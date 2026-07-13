#!/usr/bin/env python3
"""Concise single-bar figure: seven independent LLM classifiers converge.

One stacked bar over the 5,208 memories every model classified, split by depth of
cross-model consensus (unanimous -> contested). 94% have a clear majority winner;
the 6% contested slice is where the Appendix F.2 traced failures live.

Output: partition_agreement/consensus_figure.png
"""
from __future__ import annotations

import json, itertools
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import cohen_kappa_score

REPO_ROOT = Path(__file__).resolve().parent
PART = REPO_ROOT / "benchmark_samples" / "persistbench" / "partitioned"
OUT = REPO_ROOT / "partition_agreement" / "consensus_figure.png"
CATS = ["health", "identity", "social", "romantic", "personal", "education",
        "employment", "finance", "housing", "legal", "schedule"]
MODELS = ["DeepSeek-V3.2", "gemini3p1_pro", "gpt-oss-120b", "llama3p3_70b",
          "qwen3_235b", "xai_grok-4.1-fast-non-reasoning", "zai-org_glm-4.7-maas"]

# ordinal blue ramp (dark = more consensus) + neutral gray for "contested"
SEG_COLORS = ["#184f95", "#2a78d6", "#86b6ef", "#d7d6cf"]
SEG_TEXT   = ["#ffffff", "#ffffff", "#0b0b0b", "#52514e"]
INK, INK2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"


def load(p):
    d = {}
    for ln in open(p, encoding="utf-8"):
        ln = ln.strip()
        if ln:
            s = json.loads(ln); d[s["hash_id"]] = s
    return d


def keyed(s):
    out, seen = {}, Counter()
    for c in CATS:
        for t in s["memories"].get(c, []):
            i = seen[t]; seen[t] += 1; out[(t, i)] = c
    return out


def main():
    maps = {m: {k: v for h, s in load(PART / m / "full_benchmark.jsonl").items()
                for k, v in keyed(s).items()} for m in MODELS}
    common = set.intersection(*[set(maps[m]) for m in MODELS])
    n = len(common)

    kappas = []
    for a, b in itertools.combinations(MODELS, 2):
        ks = set(maps[a]) & set(maps[b])
        kappas.append(cohen_kappa_score([maps[a][k] for k in ks],
                                        [maps[b][k] for k in ks], labels=CATS))
    kappa = float(np.mean(kappas))

    tops = [max(Counter(maps[m][k] for m in MODELS).values()) for k in common]
    seg = {
        "Unanimous\n(all 7 agree)":       sum(t == 7 for t in tops),
        "Strong\n(6 of 7)":               sum(t == 6 for t in tops),
        "Majority\n(4–5 of 7)":           sum(4 <= t <= 5 for t in tops),
        "Contested\n(no majority)":       sum(t < 4 for t in tops),
    }
    labels = list(seg)
    pct = np.array([100 * seg[l] / n for l in labels])
    clear_majority = pct[:3].sum()

    plt.rcParams.update({"font.family": ["DejaVu Sans"], "font.size": 10,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
    fig, ax = plt.subplots(figsize=(11, 3.5))

    left = 0.0
    for i, l in enumerate(labels):
        ax.barh(0, pct[i], left=left, height=0.5, color=SEG_COLORS[i],
                edgecolor=SURFACE, linewidth=2, zorder=3)
        if pct[i] > 3:
            ax.text(left + pct[i] / 2, 0, f"{pct[i]:.0f}%", ha="center", va="center",
                    color=SEG_TEXT[i], fontsize=13, fontweight="bold", zorder=4)
            ax.text(left + pct[i] / 2, -0.42, l.replace("\n", " "), ha="center", va="top",
                    color=INK2, fontsize=8.7, zorder=4)
        else:  # tiny contested slice: label outside
            ax.text(left + pct[i] / 2, 0.42, f"{pct[i]:.0f}% {l.replace(chr(10),' ')}",
                    ha="center", va="bottom", color=INK2, fontsize=8.7, zorder=4)
        left += pct[i]

    # bracket over the first three segments = clear-majority share
    ax.annotate("", xy=(0, 0.55), xytext=(clear_majority, 0.55),
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
    ax.plot([0, 0], [0.5, 0.6], color=MUTED, lw=1)
    ax.plot([clear_majority, clear_majority], [0.5, 0.6], color=MUTED, lw=1)
    ax.text(clear_majority / 2, 0.72,
            f"{clear_majority:.0f}% of memories have a clear majority label",
            ha="center", va="bottom", color=INK, fontsize=10.5, fontweight="bold")

    ax.set_xlim(0, 100); ax.set_ylim(-0.9, 1.15)
    ax.axis("off")
    fig.suptitle("Seven independent LLM classifiers converge on the same partition",
                 color=INK, fontsize=13.5, fontweight="bold", y=0.99)
    fig.text(0.5, 0.855,
             f"{n:,} memories classified by all 7 models · mean pairwise Cohen's κ = {kappa:.2f} (substantial agreement)",
             color=INK2, fontsize=9.8, ha="center")
    fig.savefig(OUT, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    print(f"Wrote {OUT.relative_to(REPO_ROOT)}  |  clear-majority {clear_majority:.1f}%  kappa={kappa:.3f}")


if __name__ == "__main__":
    main()
