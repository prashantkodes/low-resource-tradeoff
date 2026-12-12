"""
12_robustness_grid.py -- P8 part A: constrained grid search (proposal §7.4).

Plan fixed in advance: docs/P8_ROBUSTNESS_PROTOCOL.md.
XGBoost and MLP on MAGIC Gamma, 9 regularisation settings each, every n / seed /
degradation condition. Each setting replaces its classifier in the five-classifier
set (other four from the main runs) and the per-dataset RQ1-RQ3 quantities are
recomputed. The centre of each grid equals Table 4 and must reproduce the main runs.

Usage:   python thesis_lab/scripts/12_robustness_grid.py          (run + analyse)
         python thesis_lab/scripts/12_robustness_grid.py --analyse (analyse only)
Outputs: outputs/robustness_grid/{runs.csv, manifest.json, *.csv, REPORT.md, figures/}
"""
import importlib.util
import itertools
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

from lab import config, data, metrics, models, provenance, splits

warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("runner", Path(__file__).with_name("09_run_degradation.py"))
runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)

DS = "magic_gamma"
OUT = config.OUTPUT_DIR / "robustness_grid"
(OUT / "figures").mkdir(parents=True, exist_ok=True)
GRIDS = {
    "xgboost": {"max_depth": [2, 3, 5], "reg_lambda": [0.1, 1.0, 10.0]},
    "mlp": {"alpha": [0.001, 0.01, 0.1], "max_iter": [100, 200, 400]},
}
CENTRE = {"xgboost": {"max_depth": 3, "reg_lambda": 1.0}, "mlp": {"alpha": 0.01, "max_iter": 200}}
DEFECTS = ["label_noise", "feature_corruption", "class_imbalance"]
COMMON_RATIOS = [1.0, 2.0, 4.0]
M = config.PRIMARY_METRIC


def settings(clf):
    g = GRIDS[clf]
    keys = list(g)
    return [dict(zip(keys, v)) for v in itertools.product(*g.values())]


def label(clf, s):
    return f"{clf}:" + ",".join(f"{k}={v}" for k, v in s.items())


def run():
    X, y, info = data.load(DS)
    num, cat = data.feature_types(X)
    pool, test = splits.make_test_split(y)
    Xt, yt = X.iloc[test], y.iloc[test]
    rows, t0 = [], time.time()
    for n in config.SAMPLE_SIZES:
        for seed in config.SEEDS:
            for defect, sev, Xtr, ytr, real, idx in runner.conditions(X, y, num, cat, pool, n, seed):
                if defect == "none":                          # validation rows: pool minus training rows
                    val = np.setdiff1d(pool, idx)
                    Xv, yv = X.iloc[val], y.iloc[val]
                for clf in GRIDS:
                    for s in settings(clf):
                        pipe = models.make_pipeline(clf, num, cat, seed)
                        pipe.set_params(**{f"clf__{k}": v for k, v in s.items()})
                        pipe.fit(Xtr, ytr)
                        te = metrics.score(yt, pipe.predict(Xt), pipe.predict_proba(Xt)[:, 1])
                        row = dict(dataset=DS, n=n, seed=seed, defect=defect, severity=sev,
                                   classifier=clf, setting=label(clf, s), is_centre=(s == CENTRE[clf]),
                                   **s, **te)
                        if defect == "none":
                            row["val_macro_f1"] = f1_score(yv, pipe.predict(Xv), average="macro")
                        rows.append(row)
            print(f"n={n} seed={seed} done ({len(rows)} fits, {time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "runs.csv", index=False)
    man = provenance.build_manifest(info["files"])
    man.update(n_fits=len(df), wall_seconds=round(time.time() - t0, 1), grids=GRIDS, dataset=DS)
    provenance.write_json(man, OUT / "manifest.json")


# ── per-dataset RQ quantities (same definitions as script 10, one dataset) ──
def block(d, defect):
    if defect == "class_imbalance":
        return d[(d.defect == defect) & d.severity.isin(COMMON_RATIOS)], COMMON_RATIOS, np.log2(COMMON_RATIOS)
    b = pd.concat([d[d.defect == "none"].assign(defect=defect), d[d.defect == defect]])
    lv = [0.0] + config.LABEL_NOISE_RATES[1:] if defect == "label_noise" else [0.0] + config.FEATURE_CORRUPTION_RATES[1:]
    return b, lv, np.array(lv)


def quantities(d):
    """d: rows of one n, five classifiers. Returns R1 (eta verdict), R2 (rho sign), R3 (ordering) + numbers."""
    out = {}
    drops = {}
    for f in DEFECTS:
        t, lv, xs = block(d, f)
        g = t[M].mean(); S = t.seed.nunique(); C = t.classifier.nunique()
        sst = ((t[M] - g) ** 2).sum()
        ss_l = C * S * ((t.groupby("severity")[M].mean() - g) ** 2).sum()
        ss_c = len(lv) * S * ((t.groupby("classifier")[M].mean() - g) ** 2).sum()
        out[f"eta_sev_{f}"], out[f"eta_clf_{f}"] = ss_l / sst, ss_c / sst
        out[f"R1_{f}"] = bool(ss_l > ss_c)
        xmap = dict(zip(lv, xs))
        sl = t.groupby(["classifier", "seed"]).apply(
            lambda u: np.polyfit(u.severity.map(xmap), u[M], 1)[0], include_groups=False).groupby("classifier").mean()
        rho = stats.spearmanr([config.COMPLEXITY_RANK[c] for c in sl.index], sl.values).statistic
        out[f"rho_{f}"], out[f"R2_{f}"] = rho, ("complex faster" if rho < 0 else "not faster")
        ref = t[t.severity == lv[0]].groupby(["classifier", "seed"])[M].mean()
        mx = t[t.severity == lv[-1]].groupby(["classifier", "seed"])[M].mean()
        drops[f] = (ref - mx).mean()
        out[f"drop_{f}"] = drops[f]
    out["R3_order"] = " > ".join(sorted(drops, key=drops.get, reverse=True)).replace(
        "label_noise", "LN").replace("class_imbalance", "CI").replace("feature_corruption", "FC")
    return out


def analyse():
    g = pd.read_csv(OUT / "runs.csv")
    res, repro = [], []
    for n in config.SAMPLE_SIZES:
        main = pd.read_csv(config.OUTPUT_DIR / f"degradation_n{n}" / "runs.csv")
        main = main[(main.dataset == DS) & main.classifier.isin(config.COMPLEXITY_ORDER)]
        base = quantities(main)
        res.append(dict(n=n, classifier="(main)", setting="Table 4", tuned=False, **base))
        for clf in GRIDS:
            gc = g[(g.n == n) & (g.classifier == clf)]
            # reproduction check: centre setting == main runs
            cen = gc[gc.is_centre].set_index(["seed", "defect", "severity"])[M]
            mm = main[main.classifier == clf].set_index(["seed", "defect", "severity"])[M]
            repro.append(dict(n=n, classifier=clf, max_abs_diff=float((cen - mm.reindex(cen.index)).abs().max())))
            val = gc[gc.defect == "none"].groupby("setting").val_macro_f1.mean()
            best = val.idxmax()
            for s, t in gc.groupby("setting"):
                d = pd.concat([main[main.classifier != clf], t[main.columns.intersection(t.columns)]])
                q = quantities(d)
                res.append(dict(n=n, classifier=clf, setting=s, tuned=(s == best),
                                val_f1=val[s], clean_test_f1=t[t.defect == "none"][M].mean(), **q))
    r = pd.DataFrame(res)
    r.to_csv(OUT / "grid_results.csv", index=False)
    pd.DataFrame(repro).to_csv(OUT / "centre_reproduces_main.csv", index=False)

    # decision rule: each R matches main in >= 7/9 settings, both classifiers, every n
    keys = [f"R1_{f}" for f in DEFECTS] + [f"R2_{f}" for f in DEFECTS] + ["R3_order"]
    summ = []
    for n in config.SAMPLE_SIZES:
        base = r[(r.n == n) & (r.classifier == "(main)")].iloc[0]
        for clf in GRIDS:
            t = r[(r.n == n) & (r.classifier == clf)]
            tuned = t[t.tuned].iloc[0]
            for k in keys:
                summ.append(dict(n=n, classifier=clf, check=k, main=str(base[k]),
                                 settings_matching=int((t[k].astype(str) == str(base[k])).sum()),
                                 tuned_matches=str(tuned[k]) == str(base[k]), tuned_value=str(tuned[k])))
    sm = pd.DataFrame(summ)
    sm["robust"] = sm.settings_matching >= 7
    sm.to_csv(OUT / "decision_rule.csv", index=False)

    # figure: drop at max severity per setting vs main
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8), sharey=True)
    for ax, n in zip(axes, config.SAMPLE_SIZES):
        for i, f in enumerate(DEFECTS):
            t = r[(r.n == n) & (r.classifier != "(main)")]
            ax.scatter(np.full(len(t), i) + np.where(t.classifier == "xgboost", -0.12, 0.12),
                       t[f"drop_{f}"], s=10, alpha=0.6, c=np.where(t.classifier == "xgboost", "C0", "C1"))
            ax.scatter(i, r[(r.n == n) & (r.classifier == "(main)")][f"drop_{f}"], marker="_", s=300, c="k")
        ax.set_xticks(range(3), ["Label noise", "Feat. corr.", "Imbalance"]); ax.set_title(f"n = {n}")
    axes[0].set_ylabel("mean F1 drop at max severity\n(MAGIC Gamma)")
    axes[0].scatter([], [], c="C0", s=10, label="XGB settings"); axes[0].scatter([], [], c="C1", s=10, label="MLP settings")
    axes[0].scatter([], [], c="k", marker="_", s=100, label="Table 4"); axes[0].legend(fontsize=6)
    fig.suptitle("Robustness: defect penalties across 18 regularisation settings"); fig.tight_layout()
    fig.savefig(OUT / "figures/fig_r1_grid_drops.png"); plt.close(fig)

    tuned = r[r.tuned][["n", "classifier", "setting", "val_f1", "clean_test_f1"]]
    allrob = bool(sm.robust.all())
    nonrob = sm[~sm.robust]
    md = lambda df: "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * df.shape[1]] +
                              ["| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |"
                               for row in df.itertuples(index=False)])
    rep = f"""# P8 part A report: constrained grid search (proposal §7.4)

> Auto-generated by `scripts/12_robustness_grid.py`. Plan: `docs/P8_ROBUSTNESS_PROTOCOL.md`.
> {len(g)} fits: XGBoost and MLP × 9 settings × MAGIC Gamma × n ∈ {config.SAMPLE_SIZES} × 5 seeds × all conditions.

## Reproduction check
The centre of each grid (= Table 4) reproduces the main runs: max |ΔF1| = {pd.DataFrame(repro).max_abs_diff.max():.2e}.

## Decision rule (each check must match Table 4 in ≥ 7 of 9 settings)
**Overall: {"conclusions NOT unduly sensitive to regularisation" if allrob else "some conclusions ARE sensitive — see below"}.**
Checks passed: {int(sm.robust.sum())}/{len(sm)}.

{md(sm[["n", "classifier", "check", "main", "settings_matching", "robust", "tuned_value"]])}

{"Non-robust checks:" + chr(10) + md(nonrob[["n", "classifier", "check", "main", "settings_matching"]]) if len(nonrob) else ""}

## Tuned settings (best validation F1 on clean data; the test set is not used)
{md(tuned)}

## Per-setting results
See `grid_results.csv`.

![drops](figures/fig_r1_grid_drops.png)
"""
    (OUT / "REPORT.md").write_text(rep)
    print(rep)


if __name__ == "__main__":
    if "--analyse" not in sys.argv:
        run()
    analyse()
