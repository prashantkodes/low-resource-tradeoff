"""
11_analyze_across_n.py -- confirmatory cross-n analysis (P6 addendum in docs/P5_PROTOCOL.md).

Reads outputs/degradation_n{100,250,500}/ (run 09 and 10 first) and asks:
  (a) is each H1 / H2 / RQ3 verdict the same at every n?   (robust = identical)
  (b) does the data-quality advantage eta2(sev) - eta2(clf) change with n?
  (c) does the drop at max severity vs the model-choice spread change with n?
Outputs: outputs/full_grid/{*.csv, figures/*.png, REPORT.md}
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

from lab import config

NS = config.SAMPLE_SIZES
OUT = config.OUTPUT_DIR / "full_grid"
(OUT / "figures").mkdir(parents=True, exist_ok=True)
DEFECTS = ["label_noise", "feature_corruption", "class_imbalance"]
DNAME = {"label_noise": "Label noise", "feature_corruption": "Feature corruption",
         "class_imbalance": "Class imbalance"}
SHORT = {"logistic_regression": "LR", "decision_tree": "DT", "random_forest": "RF",
         "xgboost": "XGB", "mlp": "MLP"}


def load(n, name, **kw):
    return pd.read_csv(config.OUTPUT_DIR / f"degradation_n{n}" / "analysis" / name, **kw)


V = {n: json.loads((config.OUTPUT_DIR / f"degradation_n{n}" / "analysis" / "verdicts.json").read_text()) for n in NS}

# (a) verdict table
rows = []
for key, label in [("H1", "H1 (quality > model)"), ("H2", "H2 (complex degrade faster)"),
                   ("H1_with_mlp_es", "H1 with original MLP (robustness)")]:
    for f in DEFECTS:
        vals = [V[n][key][f] for n in NS]
        rows.append({"hypothesis": label, "defect": DNAME[f],
                     **{f"n={n}": "yes" if v else "no" for n, v in zip(NS, vals)},
                     "robust_across_n": "yes" if len(set(vals)) == 1 else "no"})
rk = [V[n]["RQ3_ranking_max"] for n in NS]
rows.append({"hypothesis": "RQ3 ranking at max severity", "defect": "all",
             **{f"n={n}": V[n]["RQ3_ranking_max"].replace("label_noise", "LN").replace("class_imbalance", "CI")
                .replace("feature_corruption", "FC") for n in NS},
             "robust_across_n": "yes" if len(set(rk)) == 1 else "no"})
cons = [V[n]["RQ3_consistent"] for n in NS]
rows.append({"hypothesis": "RQ3 ranking consistent across models (W ≥ 0.7)", "defect": "all",
             **{f"n={n}": "yes" if c else "no" for n, c in zip(NS, cons)},
             "robust_across_n": "yes" if len(set(cons)) == 1 else "no"})
verdict = pd.DataFrame(rows)
verdict.to_csv(OUT / "verdicts_across_n.csv", index=False)

# (b) eta2 by n
eta = pd.concat([load(n, "rq1_variance_shares_by_dataset.csv").assign(n=n) for n in NS])
eta["advantage"] = eta.eta_severity - eta.eta_classifier
eta_n = eta.groupby(["defect", "n"])[["eta_severity", "eta_classifier", "eta_interaction", "eta_residual", "advantage"]].mean()
eta_n.to_csv(OUT / "variance_shares_by_n.csv")
trend = []
for f in DEFECTS:
    t = eta[eta.defect == f]
    r = stats.spearmanr(t.n, t.advantage)
    trend.append(dict(defect=f, rho_n_vs_advantage=r.statistic, p=r.pvalue, n_points=len(t)))
trend = pd.DataFrame(trend).set_index("defect")
trend.to_csv(OUT / "advantage_trend.csv")

# (c) Q vs M by n, plus slopes & RQ3 by n
qm = pd.concat([load(n, "rq1_quality_vs_model_effect.csv").assign(n=n) for n in NS]).set_index(["defect", "n"])
qm.to_csv(OUT / "quality_vs_model_by_n.csv")
r3 = pd.concat([load(n, "rq3_summary.csv").assign(n=n) for n in NS])
r3.to_csv(OUT / "rq3_by_n.csv", index=False)
sl = pd.concat([load(n, "rq2_slopes_summary.csv").assign(n=n) for n in NS]).set_index(["defect", "n"])
sl.to_csv(OUT / "slopes_by_n.csv")
ext = {n: load(n, "imbalance_extended.csv", index_col=0)["drop_vs_1to1"] for n in NS}
clean_f1 = {}
for n in NS:
    d = pd.read_csv(config.OUTPUT_DIR / f"degradation_n{n}" / "runs.csv")
    clean_f1[n] = d[(d.defect == "none") & (d.classifier != "mlp_es")].groupby("classifier")["macro_f1"].mean()
clean_f1 = pd.DataFrame(clean_f1).reindex(config.COMPLEXITY_ORDER)
clean_f1.to_csv(OUT / "clean_f1_by_n.csv")

# figures
plt.rcParams.update({"figure.dpi": 150, "font.size": 8})
fig, axes = plt.subplots(1, 3, figsize=(9, 2.8), sharey=True)
for ax, f in zip(axes, DEFECTS):
    e = eta_n.loc[f]
    ax.plot(NS, e.eta_severity, "o-", label="data quality (severity)")
    ax.plot(NS, e.eta_classifier, "s--", label="model (classifier)")
    ax.plot(NS, e.eta_interaction, "^:", label="interaction")
    ax.set_xticks(NS); ax.set_title(DNAME[f]); ax.set_xlabel("training size n")
axes[0].set_ylabel("share of variance (η²)"); axes[0].legend(fontsize=6)
fig.suptitle("Variance explained by data quality vs model choice, by training size")
fig.tight_layout(); fig.savefig(OUT / "figures/fig_g1_variance_by_n.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 3))
for f in DEFECTS:
    ax.plot(NS, qm.loc[f].Q_mean, "o-", label=f"{DNAME[f]} drop at max severity")
ax.plot(NS, qm.loc[DEFECTS[0]].M_mean, "k--", label="model-choice spread (clean)")
ax.set_xticks(NS); ax.set_xlabel("training size n"); ax.set_ylabel("macro-F1 points")
ax.legend(fontsize=6); ax.set_title("Effect of defects vs effect of model choice")
fig.tight_layout(); fig.savefig(OUT / "figures/fig_g2_effect_vs_spread_by_n.png"); plt.close(fig)


def md(frame, fmt="{:.3f}"):
    frame = frame.reset_index() if frame.index.name or isinstance(frame.index, pd.MultiIndex) else frame
    out = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * frame.shape[1]]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


report = f"""# P6 report: full grid, confirmatory analysis across n = {NS}

> Auto-generated by `scripts/11_analyze_across_n.py` from the per-n analyses (`degradation_n*/analysis/`).
> The plan is the P6 addendum in `docs/P5_PROTOCOL.md`. Primary analyses use the severity levels common to all n (imbalance up to 4:1).
> Datasets per n: {", ".join(f"n={n}: {V[n]['n_datasets']}" for n in NS)} (Pima excluded at n = 500, D-16).

## (a) Are the verdicts the same at every n?

{md(verdict)}

## (b) Variance shares by n (mean over datasets)

{md(eta_n.round(3))}

Trend of the data-quality advantage η²(severity) − η²(classifier) with n (Spearman, dataset-level points):

{md(trend)}

## (c) Drop at maximum severity (Q) vs clean model-choice spread (M)

{md(qm[["Q_mean", "M_mean", "datasets_Q_gt_M", "wilcoxon_p"]])}

## RQ2: slopes by n

{md(sl[[c for c in sl.columns if c.startswith("slope_")] + ["friedman_p", "spearman_rho"]])}

## RQ3 by n

{md(r3[["n", "level", "drop_label_noise", "drop_feature_corruption", "drop_class_imbalance", "friedman_p", "concordance_W"]].set_index(["n", "level"]))}

## Secondary: extended imbalance (drop vs 1:1)

{chr(10).join(f"- n = {n}: " + ", ".join(f"{int(k)}:1 {v:.3f}" for k, v in ext[n].items()) for n in NS)}

## Clean macro F1 by classifier and n

{md(clean_f1.rename(index=SHORT))}

![variance](figures/fig_g1_variance_by_n.png)
![effect](figures/fig_g2_effect_vs_spread_by_n.png)
"""
(OUT / "REPORT.md").write_text(report)
print(report)
