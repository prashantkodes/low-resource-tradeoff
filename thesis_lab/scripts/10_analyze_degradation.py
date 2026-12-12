"""
10_analyze_degradation.py -- runs the PRE-REGISTERED analysis in docs/P5_PROTOCOL.md.

Usage:  python thesis_lab/scripts/10_analyze_degradation.py [n]     (default n = 100)
Outputs: outputs/degradation_n{n}/analysis/*.csv, figures/*.png, REPORT.md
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
from scipy import stats

from lab import config

N = int(sys.argv[1]) if len(sys.argv) > 1 else config.PILOT_N
TAG = sys.argv[2] if len(sys.argv) > 2 else ""          # e.g. "_seeds20" (P8 part B)
IN = config.OUTPUT_DIR / f"degradation_n{N}{TAG}"
AN, FIG = IN / "analysis", IN / "figures"
AN.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
M = config.PRIMARY_METRIC
ORDER = config.COMPLEXITY_ORDER
SHORT = {"logistic_regression": "LR", "decision_tree": "DT", "random_forest": "RF",
         "xgboost": "XGB", "mlp": "MLP", "mlp_es": "MLP-ES"}
DEFECTS = ["label_noise", "feature_corruption", "class_imbalance"]
DNAME = {"label_noise": "Label noise", "feature_corruption": "Feature corruption",
         "class_imbalance": "Class imbalance"}

raw = pd.read_csv(IN / "runs.csv")
manifest = json.loads((IN / "manifest.json").read_text())
DATASETS = sorted(raw.dataset.unique())


COMMON_RATIOS = [1.0, 2.0, 4.0]      # imbalance levels shared by every n (P6 addendum, item 1)


def levels(defect):
    """Ordered severity levels including the reference, plus x-values for slopes.
    Imbalance is restricted to the ratios common to all n so verdicts are comparable."""
    if defect == "class_imbalance":
        lv = COMMON_RATIOS
        return lv, np.log2(lv)
    lv = [0.0] + sorted(raw.loc[raw.defect == defect, "severity"].unique())
    return lv, np.array(lv)


def block(defect, clfs):
    """Rows for one defect, including its reference rows, relabelled to the defect."""
    if defect == "class_imbalance":
        d = raw[(raw.defect == defect) & raw.severity.isin(COMMON_RATIOS)]
    else:
        d = pd.concat([raw[raw.defect == "none"].assign(defect=defect), raw[raw.defect == defect]])
    return d[d.classifier.isin(clfs)].copy()


def friedman(wide):
    chi, p = stats.friedmanchisquare(*[wide[c] for c in wide.columns])
    n, k = wide.shape
    return chi, p, chi / (n * (k - 1))


def kendall_w_judges(rank_matrix):
    """rank_matrix: judges x objects (ranks). W = 12 S / (m^2 (n^3 - n))."""
    m, n = rank_matrix.shape
    R = rank_matrix.sum(0)
    S = ((R - R.mean()) ** 2).sum()
    return 12 * S / (m ** 2 * (n ** 3 - n))


def md(frame, fmt="{:.3f}"):
    frame = frame.reset_index()
    out = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * frame.shape[1]]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                     for v in r) + " |")
    return "\n".join(out)


def analyse(clfs, tag):
    res = {}
    # ── RQ1.1 variance shares ──
    eta_rows = []
    for f in DEFECTS:
        lv, _ = levels(f)
        d = block(f, clfs)
        for ds in DATASETS:
            t = d[d.dataset == ds]
            g = t[M].mean()
            sst = ((t[M] - g) ** 2).sum()
            ml = t.groupby("severity")[M].mean()
            mc = t.groupby("classifier")[M].mean()
            mlc = t.groupby(["severity", "classifier"])[M].mean()
            S = t.seed.nunique()
            ss_l = len(clfs) * S * ((ml - g) ** 2).sum()
            ss_c = len(lv) * S * ((mc - g) ** 2).sum()
            inter = mlc - ml.reindex(mlc.index.get_level_values(0)).values \
                - mc.reindex(mlc.index.get_level_values(1)).values + g
            ss_i = S * (inter ** 2).sum()
            eta_rows.append(dict(defect=f, dataset=ds, eta_severity=ss_l / sst, eta_classifier=ss_c / sst,
                                 eta_interaction=ss_i / sst, eta_residual=1 - (ss_l + ss_c + ss_i) / sst))
    eta = pd.DataFrame(eta_rows)
    eta_mean = eta.groupby("defect")[["eta_severity", "eta_classifier", "eta_interaction", "eta_residual"]].mean().reindex(DEFECTS)
    eta_mean["datasets_sev_gt_clf"] = eta.assign(w=eta.eta_severity > eta.eta_classifier).groupby("defect")["w"].sum().reindex(DEFECTS)
    eta_mean["H1_supported"] = (eta_mean.eta_severity > eta_mean.eta_classifier) & (eta_mean.datasets_sev_gt_clf >= 4)
    res["eta"], res["eta_mean"] = eta, eta_mean

    # ── RQ1.2 Q vs M ──
    clean = raw[(raw.defect == "none") & raw.classifier.isin(clfs)]
    cm = clean.groupby(["dataset", "classifier"])[M].mean().unstack()
    Mspread = cm.max(axis=1) - cm.min(axis=1)
    qrows = []
    for f in DEFECTS:
        lv, _ = levels(f)
        d = block(f, clfs)
        ref = d[d.severity == lv[0]].groupby(["dataset", "seed", "classifier"])[M].mean()
        mx = d[d.severity == lv[-1]].groupby(["dataset", "seed", "classifier"])[M].mean()
        Q = (ref - mx).groupby("dataset").mean()
        w = stats.wilcoxon(Q.reindex(DATASETS), Mspread.reindex(DATASETS), method="exact")
        qrows.append(dict(defect=f, Q_mean=Q.mean(), M_mean=Mspread.mean(),
                          datasets_Q_gt_M=int((Q > Mspread.reindex(Q.index)).sum()), wilcoxon_p=w.pvalue))
    res["QM"] = pd.DataFrame(qrows).set_index("defect")
    res["M_by_dataset"] = Mspread

    # ── RQ1.3 W_quality vs W_model ──
    wrows = []
    for f in DEFECTS:
        lv, _ = levels(f)
        d = block(f, clfs)
        sm = d.groupby(["dataset", "severity", "classifier"])[M].mean()
        wq = [friedman(sm.xs(c, level="classifier").unstack("severity"))[2] for c in clfs]
        wm = [friedman(sm.xs(s, level="severity").unstack("classifier"))[2] for s in lv]
        wrows.append(dict(defect=f, W_quality_mean=np.mean(wq), W_model_mean=np.mean(wm)))
    res["W"] = pd.DataFrame(wrows).set_index("defect")

    # ── RQ2 slopes ──
    srows = []
    for f in DEFECTS:
        lv, xs = levels(f)
        xmap = dict(zip(lv, xs))
        d = block(f, clfs)
        for (ds, seed, c), t in d.groupby(["dataset", "seed", "classifier"]):
            t = t.sort_values("severity")
            slope = np.polyfit(t.severity.map(xmap), t[M], 1)[0]
            srows.append(dict(defect=f, dataset=ds, seed=seed, classifier=c, slope=slope))
    sl = pd.DataFrame(srows)
    rq2 = []
    for f in DEFECTS:
        w = sl[sl.defect == f].groupby(["dataset", "classifier"]).slope.mean().unstack()[clfs]
        chi, p, W = friedman(w)
        ms = w.mean()
        rho = stats.spearmanr([config.COMPLEXITY_RANK.get(c, 5) for c in clfs], ms.values)
        rq2.append(dict(defect=f, **{f"slope_{SHORT[c]}": ms[c] for c in clfs},
                        friedman_p=p, kendalls_w=W, spearman_rho=rho.statistic,
                        H2_supported=bool(rho.statistic <= -0.7 and p < config.ALPHA)))
    res["slopes"], res["rq2"] = sl, pd.DataFrame(rq2).set_index("defect")

    # ── RQ3 defect ranking ──
    r3 = {}
    for li, name in [(1, "level1"), (-1, "max")]:
        drops = {}
        for f in DEFECTS:
            lv, _ = levels(f)
            d = block(f, clfs)
            ref = d[d.severity == lv[0]].groupby(["dataset", "seed", "classifier"])[M].mean()
            at = d[d.severity == lv[li]].groupby(["dataset", "seed", "classifier"])[M].mean()
            drops[f] = (ref - at)
        dd = pd.DataFrame(drops)                         # index: dataset, seed, classifier
        pooled = dd.groupby("dataset").mean()
        chi, p, W = friedman(pooled)
        per_clf = dd.groupby("classifier").mean().reindex(clfs)
        ranks = per_clf.rank(axis=1, ascending=False)    # 1 = most damaging
        r3[name] = dict(pooled_mean=pooled.mean(), friedman_p=p, W=W, per_clf=per_clf,
                        ranks=ranks, concordance=kendall_w_judges(ranks.values), pooled=pooled)
    res["rq3"] = r3

    # ── secondary imbalance reference: natural-ratio clean subset (R5) ──
    nat = clean.groupby(["dataset", "seed", "classifier"])[M].mean()
    imb = raw[(raw.defect == "class_imbalance") & raw.classifier.isin(clfs)]
    imb_wide = imb.groupby(["dataset", "seed", "classifier", "severity"])[M].mean().unstack("severity")
    res["imb_vs_natural"] = imb_wide.rsub(nat, axis=0).mean()     # F1(natural clean) - F1(ratio)
    ext = raw[(raw.defect == "class_imbalance") & raw.classifier.isin(clfs)]
    ext = ext.groupby(["dataset", "seed", "classifier", "severity"])[M].mean().unstack("severity")
    res["imb_extended"] = ext.rsub(ext[1.0], axis=0).mean()        # drop vs 1:1 for every ratio at this n
    return res


main = analyse(ORDER, "main")
robust = analyse([c for c in ORDER if c != "mlp"] + ["mlp_es"], "robust")

# ── save tables ──
main["eta"].to_csv(AN / "rq1_variance_shares_by_dataset.csv", index=False)
main["eta_mean"].to_csv(AN / "rq1_variance_shares_mean.csv")
main["QM"].to_csv(AN / "rq1_quality_vs_model_effect.csv")
main["W"].to_csv(AN / "rq1_kendall_w_quality_vs_model.csv")
main["slopes"].to_csv(AN / "rq2_slopes_all.csv", index=False)
main["rq2"].to_csv(AN / "rq2_slopes_summary.csv")
for k, v in main["rq3"].items():
    v["per_clf"].to_csv(AN / f"rq3_drop_by_classifier_{k}.csv")
pd.DataFrame([dict(level=k, **{f"drop_{f}": v["pooled_mean"][f] for f in DEFECTS},
                   ranking=" > ".join(v["pooled_mean"].sort_values(ascending=False).index),
                   friedman_p=v["friedman_p"], W=v["W"], concordance_W=v["concordance"])
              for k, v in main["rq3"].items()]).to_csv(AN / "rq3_summary.csv", index=False)
main["imb_extended"].rename("drop_vs_1to1").to_csv(AN / "imbalance_extended.csv")
verdicts = dict(n=N, n_datasets=len(DATASETS),
                H1={f: bool(main["eta_mean"].loc[f, "H1_supported"]) for f in DEFECTS},
                H2={f: bool(main["rq2"].loc[f, "H2_supported"]) for f in DEFECTS},
                RQ3_ranking_max=" > ".join(main["rq3"]["max"]["pooled_mean"].sort_values(ascending=False).index),
                RQ3_consistent=bool(main["rq3"]["max"]["concordance"] >= 0.7),
                H1_with_mlp_es={f: bool(robust["eta_mean"].loc[f, "H1_supported"]) for f in DEFECTS},
                model_choice_spread=float(main["M_by_dataset"].mean()))
(AN / "verdicts.json").write_text(json.dumps(verdicts, indent=2))
robust["eta_mean"].to_csv(AN / "robust_mlp_es_variance_shares.csv")
robust["rq2"].to_csv(AN / "robust_mlp_es_slopes.csv")

# ── figures ──
plt.rcParams.update({"figure.dpi": 150, "font.size": 8})
fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharey=True)
for ax, f in zip(axes, DEFECTS):
    lv, xs = levels(f)
    for c in ORDER + ["mlp_es"]:
        d = block(f, [c]).groupby("severity")[M].mean().reindex(lv)
        ax.plot(range(len(lv)), d.values, "o-" if c != "mlp_es" else "x:", label=SHORT[c],
                color=None if c != "mlp_es" else "0.5")
    ax.set_xticks(range(len(lv)), [f"{int(v)}:1" if f == "class_imbalance" else f"{int(v*100)}%" for v in lv])
    ax.set_title(DNAME[f])
axes[0].set_ylabel("macro-F1 (mean of 6 datasets × 5 seeds)"); axes[-1].legend(fontsize=6)
fig.suptitle(f"Degradation curves, n = {N}"); fig.tight_layout()
fig.savefig(FIG / "fig_p1_degradation_curves.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 3))
em = main["eta_mean"][["eta_severity", "eta_classifier", "eta_interaction", "eta_residual"]]
bottom = np.zeros(len(em))
for col, lab in zip(em.columns, ["data quality (severity)", "model (classifier)", "interaction", "residual (seed)"]):
    ax.bar([DNAME[f] for f in em.index], em[col], bottom=bottom, label=lab); bottom += em[col].values
ax.set_ylabel("share of variance in macro-F1 (η²)"); ax.legend(fontsize=6, loc="upper right")
ax.set_title(f"RQ1: what drives performance? (mean of {len(DATASETS)} datasets, n = {N})")
fig.tight_layout(); fig.savefig(FIG / "fig_p2_variance_shares.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 2.8))
hm = pd.concat({f"{DNAME[f][:5]}-{n}": main["rq3"][n]["per_clf"][f] for f in DEFECTS for n in ["level1", "max"]}, axis=1)
im = ax.imshow(hm.values, cmap="Reds", aspect="auto")
ax.set_xticks(range(hm.shape[1]), hm.columns, rotation=20); ax.set_yticks(range(len(hm)), [SHORT[c] for c in hm.index])
for i in range(hm.shape[0]):
    for j in range(hm.shape[1]):
        ax.text(j, i, f"{hm.values[i, j]:.3f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax, label="ΔF1 (drop)"); ax.set_title("RQ3: F1 drop by defect and classifier")
fig.tight_layout(); fig.savefig(FIG / "fig_p3_drop_heatmap.png"); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(9, 2.6))
for ax, f in zip(axes, DEFECTS):
    s = main["slopes"][main["slopes"].defect == f].groupby(["dataset", "classifier"]).slope.mean().unstack()[ORDER]
    ax.bar([SHORT[c] for c in ORDER], s.mean(), yerr=s.std() / np.sqrt(len(s)), capsize=2)
    ax.axhline(0, color="k", lw=0.6); ax.set_title(DNAME[f])
axes[0].set_ylabel("slope of F1 vs severity\n(more negative = degrades faster)")
fig.suptitle("RQ2: degradation slope by complexity (low → high)"); fig.tight_layout()
fig.savefig(FIG / "fig_p4_slopes.png"); plt.close(fig)

# ── report ──
em = main["eta_mean"]; qm = main["QM"]; W = main["W"]; r2 = main["rq2"]; r3m = main["rq3"]["max"]; r31 = main["rq3"]["level1"]
rank_max = r3m["pooled_mean"].sort_values(ascending=False)
yes = lambda b: "**supported**" if b else "**not supported**"
conv = raw[raw.classifier == "mlp"].convergence_warning.mean()

report = f"""# P5 report: degradation pilot, n = {N}

> Auto-generated by `scripts/10_analyze_degradation.py` from `outputs/degradation_n{N}/runs.csv`.
> The analysis follows the plan fixed in advance in `docs/P5_PROTOCOL.md`. This is pilot scale (n = {N} only): results are **exploratory**; P6 is confirmatory.

## Provenance
{manifest['n_runs']} runs · {len(DATASETS)} datasets × {raw.seed.nunique()} seeds × 10 conditions × 6 classifiers · created {manifest['created_utc']} · {manifest['wall_seconds']} s.
scikit-learn {manifest['packages']['scikit-learn']}, xgboost {manifest['packages']['xgboost']}. Hashes: `manifest.json`.
MLP (option B) hit the 200-epoch cap in {conv:.0%} of runs (recorded in `convergence_warning`).

## RQ1: data quality vs model complexity

### RQ1.1 Variance shares (primary criterion)

{md(em)}

{"".join(f"- {DNAME[f]}: η²(severity) = {em.loc[f, 'eta_severity']:.3f} vs η²(classifier) = {em.loc[f, 'eta_classifier']:.3f}; severity larger in {int(em.loc[f, 'datasets_sev_gt_clf'])}/6 datasets → H1 {yes(em.loc[f, 'H1_supported'])}.{chr(10)}" for f in DEFECTS)}
### RQ1.2 Size of the effect in F1 points

Q = mean F1 drop at maximum severity; M = clean model-choice spread (best − worst classifier).

{md(qm)}

### RQ1.3 Friedman effect sizes

{md(W)}

## RQ2: do more complex models degrade faster?

Slope of macro-F1 against severity (per unit rate; for imbalance, per doubling of the ratio):

{md(r2)}

{"".join(f"- {DNAME[f]}: Spearman ρ(complexity, slope) = {r2.loc[f, 'spearman_rho']:.2f}, Friedman p = {r2.loc[f, 'friedman_p']:.3f} → H2 {yes(r2.loc[f, 'H2_supported'])}.{chr(10)}" for f in DEFECTS)}
## RQ3: which defect hurts most?

Mean F1 drop at **maximum** severity (30% / 30% / 4:1), pooled over classifiers:
{", ".join(f"{DNAME[f]} {v:.3f}" for f, v in rank_max.items())}.
Friedman across the 3 defects (blocks = datasets): p = {r3m['friedman_p']:.4f}, W = {r3m['W']:.2f}.
Consistency of the ranking across the 5 model families: Kendall's W = {r3m['concordance']:.2f}
→ ranking {'holds' if r3m['concordance'] >= 0.7 else 'does not hold'} across model families (pre-registered threshold 0.7).

Drop by classifier (maximum severity):

{md(r3m['per_clf'].rename(index=SHORT))}

At **level 1** (10% / 10% / 2:1): {", ".join(f"{DNAME[f]} {v:.3f}" for f, v in r31['pooled_mean'].sort_values(ascending=False).items())};
Friedman p = {r31['friedman_p']:.4f}; concordance W = {r31['concordance']:.2f}.

Caveat: severity levels are matched by index, not by an equal physical amount of damage across defect types.

## Secondary: imbalance relative to the natural-ratio clean subset (review item R5)

Mean F1 drop relative to the clean natural-ratio subset, by imbalance ratio: {", ".join(f"{int(k)}:1 {v:.3f}" for k, v in main['imb_vs_natural'].items())}.

Extended imbalance (secondary; drop relative to 1:1, all ratios available at this n): {", ".join(f"{int(k)}:1 {v:.3f}" for k, v in main['imb_extended'].items())}.

## Robustness: proposal MLP (`mlp_es`, option A) in place of option B

Variance shares:

{md(robust['eta_mean'][['eta_severity', 'eta_classifier', 'eta_interaction', 'H1_supported']])}

H2 verdicts with `mlp_es`: {", ".join(f"{DNAME[f]} {'supported' if robust['rq2'].loc[f, 'H2_supported'] else 'not supported'} (ρ = {robust['rq2'].loc[f, 'spearman_rho']:.2f})" for f in DEFECTS)}.

## Figures
![curves](figures/fig_p1_degradation_curves.png)
![shares](figures/fig_p2_variance_shares.png)
![drops](figures/fig_p3_drop_heatmap.png)
![slopes](figures/fig_p4_slopes.png)
"""
(IN / "REPORT.md").write_text(report)
print(report)
