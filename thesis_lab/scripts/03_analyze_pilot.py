"""
03_analyze_pilot.py -- statistics, figures and an auto-generated report for
the clean n=100 pilot.

What the CLEAN pilot can and cannot answer (see docs/PILOT_PROTOCOL.md):
  RQ1 -> the MODEL-COMPLEXITY half: how much does macro-F1 move when only the
         classifier changes? (Friedman + Nemenyi + Kendall's W, and the
         "model-choice spread" in F1 points: the yardstick that degradation
         effects will later be compared against.)
  RQ2 -> the BASELINE for the interaction: overfitting gap (train-test F1)
         and seed instability, by complexity rank. A defect-driven interaction
         is only measurable once degradation is switched on.
  RQ3 -> the REFERENCE POINT: clean F1 per (dataset, classifier) from which
         every future defect "penalty" (F1 drop) is computed.

Run:  python thesis_lab/scripts/03_analyze_pilot.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy import stats

from lab import config

IN = config.OUTPUT_DIR / config.PILOT_NAME
AN = IN / "analysis"
FIG = IN / "figures"
AN.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

df = pd.read_csv(IN / "runs.csv")
manifest = json.loads((IN / "manifest.json").read_text())
M = config.PRIMARY_METRIC
ORDER = config.COMPLEXITY_ORDER
SHORT = {"logistic_regression": "LR", "decision_tree": "DT", "random_forest": "RF",
         "xgboost": "XGB", "mlp": "MLP"}


def md_table(frame, floatfmt="{:.3f}"):
    """DataFrame -> GitHub markdown (no extra dependency)."""
    frame = frame.reset_index()
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in frame.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def friedman(wide):
    """Friedman test over columns (treatments) with rows as blocks.
    Effect size: Kendall's W = chi2 / (N (k-1))  (see DECISION_LOG D-06)."""
    chi2, p = stats.friedmanchisquare(*[wide[c] for c in wide.columns])
    n, k = wide.shape
    return {"chi2": chi2, "p_value": p, "n_blocks": n, "k": k,
            "kendalls_w": chi2 / (n * (k - 1))}


# ── 1. Descriptives: mean ± SD over seeds ──────────────────────────────────────
agg = df.groupby(["dataset", "classifier"])[config.METRICS + ["train_macro_f1"]] \
        .agg(["mean", "std"])
agg.to_csv(AN / "summary_by_dataset_classifier.csv")

mean_f1 = df.pivot_table(index="dataset", columns="classifier", values=M, aggfunc="mean")[ORDER]
sd_f1 = df.pivot_table(index="dataset", columns="classifier", values=M, aggfunc="std")[ORDER]
mean_f1.to_csv(AN / "rq3_clean_reference_macro_f1.csv")       # reference for future drops

# ── 2. RQ1 (complexity half): Friedman over classifiers ────────────────────────
# Primary (Demšar 2006): blocks = datasets, value = mean over seeds.
fr_primary = friedman(mean_f1)
# Secondary: blocks = dataset x seed (30 blocks) -> more power, less independence.
wide_ds_seed = df.pivot_table(index=["dataset", "seed"], columns="classifier", values=M)[ORDER]
fr_secondary = friedman(wide_ds_seed)

ranks = mean_f1.rank(axis=1, ascending=False)
avg_rank = ranks.mean().reindex(ORDER)
nem_primary = sp.posthoc_nemenyi_friedman(mean_f1.values)
nem_primary.index = nem_primary.columns = ORDER
nem_secondary = sp.posthoc_nemenyi_friedman(wide_ds_seed.values)
nem_secondary.index = nem_secondary.columns = ORDER
nem_primary.to_csv(AN / "rq1_nemenyi_blocks_dataset.csv")
nem_secondary.to_csv(AN / "rq1_nemenyi_blocks_dataset_seed.csv")

# Model-choice spread: best minus worst classifier mean F1 per dataset.
spread = pd.DataFrame({
    "best": mean_f1.idxmax(axis=1), "best_f1": mean_f1.max(axis=1),
    "worst": mean_f1.idxmin(axis=1), "worst_f1": mean_f1.min(axis=1)})
spread["model_choice_spread"] = spread["best_f1"] - spread["worst_f1"]
spread.to_csv(AN / "rq1_model_choice_spread.csv")

# Same idea, seed noise: SD of F1 across seeds for a fixed classifier.
seed_noise = sd_f1.mean(axis=1)

fr_tab = pd.DataFrame([dict(blocks="datasets (seed-averaged) [primary]", **fr_primary),
                       dict(blocks="dataset x seed [secondary]", **fr_secondary)]).set_index("blocks")
fr_tab.to_csv(AN / "rq1_friedman.csv")

# ── 3. RQ2 baseline: overfitting gap + instability vs complexity ───────────────
df["overfit_gap"] = df["train_macro_f1"] - df[M]
gap = df.groupby("classifier")["overfit_gap"].agg(["mean", "std"]).reindex(ORDER)
inst = sd_f1.mean().reindex(ORDER)            # mean across datasets of seed-SD
rq2 = pd.DataFrame({"complexity_rank": [config.COMPLEXITY_RANK[c] for c in ORDER],
                    "train_f1": df.groupby("classifier")["train_macro_f1"].mean().reindex(ORDER),
                    "test_f1": df.groupby("classifier")[M].mean().reindex(ORDER),
                    "overfit_gap": gap["mean"], "seed_sd_f1": inst}, index=ORDER)
rho_gap = stats.spearmanr(rq2["complexity_rank"], rq2["overfit_gap"])
rho_sd = stats.spearmanr(rq2["complexity_rank"], rq2["seed_sd_f1"])
rq2.to_csv(AN / "rq2_baseline_overfit_instability.csv")

# ── 4. Secondary metrics agree? (rank correlation across all 150 runs) ─────────
metric_corr = df[config.METRICS].corr(method="spearman")
metric_corr.to_csv(AN / "metric_agreement_spearman.csv")

# ── 5. Figures ─────────────────────────────────────────────────────────────────
plt.rcParams.update({"figure.dpi": 150, "font.size": 9})

fig, ax = plt.subplots(figsize=(6.4, 3.6))
im = ax.imshow(mean_f1.values, cmap="viridis", aspect="auto")
ax.set_xticks(range(len(ORDER)), [SHORT[c] for c in ORDER])
ax.set_yticks(range(len(mean_f1)), mean_f1.index)
for i in range(mean_f1.shape[0]):
    for j in range(mean_f1.shape[1]):
        v = mean_f1.values[i, j]
        ax.text(j, i, f"{v:.3f}\n±{sd_f1.values[i, j]:.3f}", ha="center", va="center",
                fontsize=7, color="white" if v < mean_f1.values.mean() else "black")
ax.set_xlabel("Classifier (low → high complexity)")
ax.set_title("Clean pilot, n = 100: macro-F1 (mean ± SD over 5 seeds)")
fig.colorbar(im, ax=ax, label="macro-F1")
fig.tight_layout(); fig.savefig(FIG / "fig1_heatmap_macro_f1.png"); plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(8, 4.8), sharex=True)
for ax, ds in zip(axes.flat, config.DATASETS):
    d = df[df.dataset == ds]
    ax.boxplot([d[d.classifier == c][M] for c in ORDER], tick_labels=[SHORT[c] for c in ORDER])
    ax.set_title(ds, fontsize=8)
fig.supylabel("macro-F1 (5 seeds)")
fig.suptitle("Seed variability by classifier, clean n = 100")
fig.tight_layout(); fig.savefig(FIG / "fig2_seed_boxplots.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 3.2))
x = np.arange(len(ORDER))
ax.bar(x - 0.2, rq2["train_f1"], 0.4, label="train")
ax.bar(x + 0.2, rq2["test_f1"], 0.4, label="test")
for i, g in enumerate(rq2["overfit_gap"]):
    ax.text(i, rq2["train_f1"].iloc[i] + 0.01, f"gap {g:.3f}", ha="center", fontsize=7)
ax.set_xticks(x, [SHORT[c] for c in ORDER]); ax.set_ylim(0, 1.1)
ax.set_ylabel("macro-F1 (mean of 30 runs)"); ax.legend(loc="lower right")
ax.set_title("RQ2 baseline: train vs test (overfitting gap)")
fig.tight_layout(); fig.savefig(FIG / "fig3_overfitting_gap.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 2.2))
sp.critical_difference_diagram(avg_rank.rename(index=SHORT),
                               nem_primary.rename(index=SHORT, columns=SHORT), ax=ax)
ax.set_title("Critical-difference diagram (blocks = datasets)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "fig4_cd_diagram.png"); plt.close(fig)

# ── 6. Auto-generated report (numbers are pasted by code, never by hand) ───────
sig = lambda p: "significant" if p < config.ALPHA else "not significant"
pairs = [(a, b, nem_secondary.loc[a, b]) for i, a in enumerate(ORDER) for b in ORDER[i + 1:]
         if nem_secondary.loc[a, b] < config.ALPHA]
pairs_txt = ", ".join(f"{SHORT[a]} vs {SHORT[b]} (p={p:.3f})" for a, b, p in pairs) or "none"

report = f"""# Pilot report: n = 100, clean data (no degradation)

> Auto-generated by `scripts/03_analyze_pilot.py` from `outputs/{config.PILOT_NAME}/runs.csv`.
> Do not edit numbers by hand. Re-run the script instead.

## 1. Provenance (proof of what was run)

| Item | Value |
|---|---|
| Runs | {manifest['n_runs']} (6 datasets × 5 seeds × 5 classifiers) |
| Created (UTC) | {manifest['created_utc']} |
| Wall time | {manifest['wall_seconds']} s |
| Python | {manifest['python']} on {manifest['platform']} |
| Packages | {", ".join(f"{k} {v}" for k, v in manifest['packages'].items())} |

SHA-256 hashes of every raw data file and source file: `manifest.json`.
Exact training rows for every (dataset, seed): `train_indices.json`.
Control checks: `../pipeline_checks.txt`.

## 2. Clean macro-F1 by dataset × classifier (mean over 5 seeds)

{md_table(mean_f1.rename(columns=SHORT))}

Seed SD (same layout):

{md_table(sd_f1.rename(columns=SHORT))}

## 3. RQ1, complexity half: does model choice matter on clean n = 100 data?

{md_table(fr_tab[['chi2', 'p_value', 'n_blocks', 'k', 'kendalls_w']])}

* Primary test (blocks = datasets, Demšar 2006): χ² = {fr_primary['chi2']:.2f},
  p = {fr_primary['p_value']:.4f}: **{sig(fr_primary['p_value'])}**, Kendall's W = {fr_primary['kendalls_w']:.2f}.
  With only 6 blocks this test has low power. Treat it as indicative.
* Secondary test (30 dataset×seed blocks): χ² = {fr_secondary['chi2']:.2f},
  p = {fr_secondary['p_value']:.4g}: **{sig(fr_secondary['p_value'])}**, W = {fr_secondary['kendalls_w']:.2f}.
* Nemenyi pairs significant at α = {config.ALPHA} (30 blocks): {pairs_txt}.
* Average rank (1 = best, blocks = datasets): {", ".join(f"{SHORT[c]} {r:.2f}" for c, r in avg_rank.items())}.

**Model-choice spread** (best minus worst classifier, F1 points). This is the yardstick for RQ1.
When degradation is switched on, a defect "beats" model choice if its F1 drop is larger than this:

{md_table(spread)}

Mean spread across datasets: **{spread['model_choice_spread'].mean():.3f}**,
against a mean seed SD of **{seed_noise.mean():.3f}** (sampling noise alone).

## 4. RQ2 baseline: overfitting and instability by complexity

{md_table(rq2)}

* Spearman ρ (complexity rank vs overfitting gap) = {rho_gap.statistic:.2f} (p = {rho_gap.pvalue:.3f}, k = 5).
* Spearman ρ (complexity rank vs seed SD) = {rho_sd.statistic:.2f} (p = {rho_sd.pvalue:.3f}, k = 5).
* With only 5 classifiers, ρ is descriptive, not inferential. H2 is about the *slope under degradation*.
  These numbers are the severity-0 intercepts for that slope.

## 5. RQ3 reference point

`analysis/rq3_clean_reference_macro_f1.csv` stores the clean F1 for every (dataset, classifier).
Every future defect penalty is computed as Δ = F1(clean) − F1(defect, severity) for the
**same dataset, seed and classifier**, a paired design.

## 6. Do the secondary metrics agree? (Spearman over all runs)

{md_table(metric_corr)}

## 7. Figures

![heatmap](figures/fig1_heatmap_macro_f1.png)
![seeds](figures/fig2_seed_boxplots.png)
![gap](figures/fig3_overfitting_gap.png)
![cd](figures/fig4_cd_diagram.png)
"""
(IN / "REPORT.md").write_text(report)
print(report)
