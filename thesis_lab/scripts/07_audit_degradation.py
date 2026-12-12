"""
07_audit_degradation.py -- shows that each defect does what it claims, on real data.

For every dataset at n = 100 and seeds 0-4, it records the INTENDED severity
next to the REALISED one, and draws before/after figures.

Outputs (outputs/degradation_audit/):
  audit_label_noise.csv, audit_imbalance.csv, audit_feature_corruption.csv
  audit_summary.csv                                   (realised means per level)
  fig_d1_realised_vs_intended.png
  fig_d2_feature_before_after.png                     (Pima Glucose, 0% vs 30%)
  fig_d3_imbalance_class_counts.png
  manifest.json
Run:  python thesis_lab/scripts/07_audit_degradation.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lab import config, data, provenance, splits
from lab.degradation import (apply_feature_corruption, apply_label_noise,
                             draw_imbalanced_subset, majority_class)

OUT = config.OUTPUT_DIR / "degradation_audit"
OUT.mkdir(parents=True, exist_ok=True)
N = config.PILOT_N

ln_rows, im_rows, fc_rows, files = [], [], [], []
for ds in config.DATASETS:
    X, y, info = data.load(ds)
    files += info["files"]
    num, cat = data.feature_types(X)
    pool, _ = splits.make_test_split(y)
    maj = majority_class(y)
    for seed in config.SEEDS:
        sub = splits.draw_subset(y, pool, N, seed)
        Xs, ys = X.iloc[sub].reset_index(drop=True), y.iloc[sub].reset_index(drop=True)
        for r in config.LABEL_NOISE_RATES:
            yn, _ = apply_label_noise(ys, r, seed)
            ln_rows.append(dict(dataset=ds, seed=seed, intended=r,
                                realised=(yn != ys).mean(), pos_rate_before=ys.mean(),
                                pos_rate_after=yn.mean()))
        for ratio in config.IMBALANCE_RATIOS[N]:
            idx, inf = draw_imbalanced_subset(y, pool, N, ratio, seed)
            yy = y.iloc[idx]
            im_rows.append(dict(dataset=ds, seed=seed, intended_ratio=ratio,
                                n_majority=int((yy == maj).sum()), n_minority=int((yy != maj).sum()),
                                realised_ratio=(yy == maj).sum() / (yy != maj).sum()))
        for r in config.FEATURE_CORRUPTION_RATES:
            Xc, inf = apply_feature_corruption(Xs, num, cat, r, seed)
            ch_num = [(~np.isclose(Xc[c].astype(float), Xs[c].astype(float))).mean() for c in num]
            ch_cat = [(Xc[c].values != Xs[c].values).mean() for c in cat]
            fc_rows.append(dict(dataset=ds, seed=seed, intended=r,
                                intended_categorical=min(r, config.CATEGORICAL_CORRUPTION_MAX) if cat else np.nan,
                                realised_numeric=np.mean(ch_num) if num else np.nan,
                                realised_categorical=np.mean(ch_cat) if cat else np.nan,
                                min_col_numeric=np.min(ch_num) if num else np.nan))

ln, im, fc = pd.DataFrame(ln_rows), pd.DataFrame(im_rows), pd.DataFrame(fc_rows)
ln.to_csv(OUT / "audit_label_noise.csv", index=False)
im.to_csv(OUT / "audit_imbalance.csv", index=False)
fc.to_csv(OUT / "audit_feature_corruption.csv", index=False)

summary = pd.concat([
    ln.groupby("intended")["realised"].agg(["mean", "min", "max"]).assign(defect="label_noise"),
    fc.groupby("intended")["realised_numeric"].agg(["mean", "min", "max"]).assign(defect="feature_numeric"),
    fc.groupby("intended")["realised_categorical"].agg(["mean", "min", "max"]).assign(defect="feature_categorical"),
    im.groupby("intended_ratio")["realised_ratio"].agg(["mean", "min", "max"]).assign(defect="imbalance_ratio"),
]).reset_index().rename(columns={"index": "level"})
summary.to_csv(OUT / "audit_summary.csv", index=False)
per_ds_num = fc.groupby(["dataset", "intended"])["realised_numeric"].mean().unstack()
per_ds_num.to_csv(OUT / "audit_numeric_corruption_by_dataset.csv")

# ── Figures ───────────────────────────────────────────────────────────────────
plt.rcParams.update({"figure.dpi": 150, "font.size": 8})
fig, axes = plt.subplots(1, 2, figsize=(7.5, 3))
lv = config.LABEL_NOISE_RATES
axes[0].plot(lv, lv, "k--", lw=0.8, label="intended")
axes[0].plot(lv, ln.groupby("intended")["realised"].mean(), "o-", label="label noise (realised)")
axes[0].plot(lv, fc.groupby("intended")["realised_numeric"].mean(), "s-", label="numeric cells (realised)")
axes[0].plot(lv, fc.groupby("intended")["realised_categorical"].mean(), "^-", label="categorical cells (realised)")
axes[0].set_xlabel("intended rate"); axes[0].set_ylabel("realised fraction changed")
axes[0].set_title("Label noise and feature corruption"); axes[0].legend(fontsize=6)
rr = config.IMBALANCE_RATIOS[N]
axes[1].plot(rr, rr, "k--", lw=0.8, label="intended")
axes[1].plot(rr, im.groupby("intended_ratio")["realised_ratio"].mean(), "o-", label="realised")
axes[1].set_xlabel("intended majority:minority"); axes[1].set_ylabel("realised ratio")
axes[1].set_title("Class imbalance"); axes[1].legend(fontsize=6)
fig.suptitle(f"D1: Intended vs realised severity (6 datasets × 5 seeds, n = {N})")
fig.tight_layout(); fig.savefig(OUT / "fig_d1_realised_vs_intended.png"); plt.close(fig)

X, y, _ = data.load("pima_diabetes")
num, cat = data.feature_types(X)
pool, _ = splits.make_test_split(y)
sub = splits.draw_subset(y, pool, N, 0)
Xs = X.iloc[sub].reset_index(drop=True)
Xc, _ = apply_feature_corruption(Xs, num, cat, 0.3, 0)
fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8))
for ax, col in zip(axes, ["Glucose", "Age"]):
    bins = np.linspace(Xs[col].min(), Xs[col].max(), 20)
    ax.hist(Xs[col], bins=bins, alpha=0.6, label="clean")
    ax.hist(Xc[col], bins=bins, alpha=0.6, label="30% corrupted")
    ax.set_title(f"Pima {col}: same range, values replaced"); ax.legend(fontsize=6)
fig.suptitle("D2: Feature corruption before/after (n = 100, seed 0)")
fig.tight_layout(); fig.savefig(OUT / "fig_d2_feature_before_after.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 2.8))
s0 = im[im.seed == 0].groupby("intended_ratio")[["n_majority", "n_minority"]].mean()
x = np.arange(len(s0))
ax.bar(x - 0.2, s0["n_majority"], 0.4, label="majority")
ax.bar(x + 0.2, s0["n_minority"], 0.4, label="minority")
ax.axhline(config.MIN_MINORITY, color="red", ls="--", lw=0.8)
ax.text(len(x) - 0.6, config.MIN_MINORITY + 2, f"floor = {config.MIN_MINORITY}", color="red", fontsize=7)
ax.set_xticks(x, [f"{r}:1" for r in s0.index]); ax.set_ylabel("rows in training set")
ax.set_title(f"D3: Class imbalance levels at fixed n = {N}"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "fig_d3_imbalance_class_counts.png"); plt.close(fig)

provenance.write_json(provenance.build_manifest(files), OUT / "manifest.json")
print(summary.round(3).to_string(index=False))
print("\nNumeric realised fraction by dataset:\n", per_ds_num.round(3).to_string())
print(f"\nLabel-noise effect on positive rate (30%): "
      f"{ln[ln.intended == 0.3].pos_rate_before.mean():.3f} -> {ln[ln.intended == 0.3].pos_rate_after.mean():.3f}")
print(f"-> {OUT}")
