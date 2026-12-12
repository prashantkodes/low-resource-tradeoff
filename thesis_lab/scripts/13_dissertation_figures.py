"""
13_dissertation_figures.py -- methodology flowchart and project Gantt chart for the dissertation.

The flowchart is redrawn to match the FINAL method (Kendall's W, imbalance ratios,
pre-registered analysis, robustness checks); the proposal version (Thesis/*.svg) is out of date.
The Gantt chart shows the proposal plan (Thesis/Dissertation Gantt Chart ... .html) against
the actual dates recorded in docs/LAB_NOTEBOOK.md.

Usage:   python thesis_lab/scripts/13_dissertation_figures.py
Outputs: outputs/figures_dissertation/{fig_methodology_flowchart.png, fig_gantt.png}
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from lab import config

OUT = config.OUTPUT_DIR / "figures_dissertation"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 8})


def flowchart():
    fig, ax = plt.subplots(figsize=(6.3, 8.2))
    ax.set_xlim(0, 100); ax.set_ylim(0, 132); ax.axis("off")

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                    fc=fc, ec="#333333", lw=0.8))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontweight="bold", fontsize=8.5)
        ax.text(x + w / 2, y + h - 6.0, body, ha="center", va="top", fontsize=7.2, linespacing=1.35)

    def arrow(x1, y1, x2, y2, style="-|>"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=9,
                                     color="#333333", lw=0.8))

    box(20, 120, 60, 10, "1. Benchmark datasets",
        "6 public tabular binary tasks (UCI): Spambase, Wine (Red),\nPima, Mushroom, Adult, MAGIC Gamma", "#E3EEF9")
    box(20, 104, 60, 11, "2. Frozen split and subset sampling",
        "Stratified 70/30 split (seed 42) → clean test set, never modified\n"
        "Stratified training subsets n = 100 / 250 / 500 from the pool · seeds 0–4", "#E3EEF9")
    box(2, 82, 46, 17, "3a. Degradation (training copy only)",
        "Label noise 0 / 10 / 20 / 30%\nFeature corruption 0 / 10 / 20 / 30%\n"
        "Class imbalance 1:1 → 8:1 (fixed n)\nexact, nested, seeded severities", "#FBE9E2")
    box(52, 82, 46, 17, "3b. Classifier complexity axis",
        "LR < DT < RF < XGBoost < MLP\nfixed small-sample regularisation\n"
        "(MLP early stopping off; original\nsetting kept as robustness model)", "#E6F4EE")
    box(20, 64, 60, 12, "4. Train and evaluate (5,580 runs)",
        "Leakage-safe pipeline (preprocessing fitted on training rows)\n"
        "Macro F1 (primary) · MCC · balanced accuracy · AUC-ROC", "#EFEEFB")
    box(20, 44, 60, 14, "5. Pre-registered analysis",
        "RQ1: variance shares η² · drop vs model-choice spread\nRQ2: degradation slopes vs complexity rank\n"
        "RQ3: defect ranking · Friedman, Nemenyi, Kendall's W", "#EFEEFB")
    box(20, 26, 60, 12, "6. Confirmation and robustness",
        "Verdicts compared across n = 100 / 250 / 500\n"
        "Grid search (XGB, MLP) · 20-seed check · original MLP", "#F4F1E8")
    box(20, 10, 60, 10, "7. Findings mapped to RQ1 · RQ2 · RQ3",
        "Practical guidance for 100–500 labelled instances", "#E3EEF9")
    ax.text(50, 3, "Provenance at every stage: SHA-256 hashes, training indices, package versions, automated checks",
            ha="center", fontsize=6.8, style="italic", color="#444444")

    arrow(50, 120, 50, 115.4)
    arrow(40, 104, 25, 99.4); arrow(60, 104, 75, 99.4)
    arrow(25, 82, 40, 76.4); arrow(75, 82, 60, 76.4)
    arrow(50, 64, 50, 58.4); arrow(50, 44, 50, 38.4); arrow(50, 26, 50, 20.4)
    fig.tight_layout()
    fig.savefig(OUT / "fig_methodology_flowchart.png", dpi=200); plt.close(fig)


def gantt():
    months = ["Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan"]      # Jun 2026 - Jan 2027
    # planned: proposal Gantt (start, end in months from 1 Jun 2026)
    plan = [("Setup & literature", 0, 1), ("Pipeline engineering", 1, 2), ("Experimental runs", 2, 4),
            ("Statistical analysis", 4, 5), ("Dissertation writing", 5, 7), ("Finalisation", 7, 7.7)]
    # actual, from docs/LAB_NOTEBOOK.md and manifests: every entry is dated 12 Dec 2026
    # (Dec = month index 6; 12 Dec ≈ 6.37). Earlier work (setup, literature) was not logged.
    actual = {k: (6.33, 6.40) for k in ["Pipeline engineering", "Experimental runs",
                                          "Statistical analysis", "Dissertation writing"]}
    revised = {"Dissertation writing": (6.37, 7.2), "Finalisation": (7.2, 7.7)}
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    for i, (name, s, e) in enumerate(plan):
        y = len(plan) - 1 - i
        ax.barh(y + 0.18, e - s, left=s, height=0.32, color="#C9D7E8", edgecolor="#5B7BA6", lw=0.6,
                label="Planned (proposal)" if i == 0 else None)
        if name in actual:
            a, b = actual[name]
            ax.barh(y - 0.18, b - a, left=a, height=0.32, color="#2E6B3F",
                    label="Completed 12 Dec 2026 (lab notebook)" if name == "Pipeline engineering" else None)
        if name in revised:
            a, b = revised[name]
            ax.barh(y - 0.18, b - a, left=a, height=0.32, color="#E8B04B", hatch="///", edgecolor="#9A6A12", lw=0.4,
                    label="Revised plan" if name == "Finalisation" else None)
    ax.axvline(6.37, color="#C0392B", lw=1.2); ax.text(6.4, len(plan) - 0.35, "status\n12 Dec 2026",
                                                       color="#C0392B", fontsize=6.5, va="top")
    ax.plot(7.7, -0.5, marker="D", color="#C0392B", ms=6, clip_on=False)
    ax.text(7.62, -0.95, "submission", ha="right", fontsize=6.5, color="#C0392B")
    ax.set_yticks(range(len(plan)), [p[0] for p in plan][::-1])
    ax.set_xticks([m + 0.5 for m in range(8)], months, minor=False)
    ax.set_xticks(range(9), minor=True); ax.grid(axis="x", which="minor", lw=0.4, color="#DDDDDD")
    ax.tick_params(axis="x", which="major", length=0); ax.set_xlim(0, 8); ax.set_ylim(-1.1, len(plan) - 0.4)
    ax.set_xlabel("June 2026 – January 2027")
    ax.legend(fontsize=6.5, loc="lower left", frameon=False, ncol=3, bbox_to_anchor=(0, -0.42))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "fig_gantt.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    flowchart(); gantt()
    print("written:", sorted(p.name for p in OUT.iterdir()))
