"""
08_supervisory_crosscheck.py -- independent cross-check of the validation,
written as a supervisor would audit it. It uses code paths DIFFERENT from
the ones that produced the results.

  X1  reproducibility: re-running the clean pilot reproduces runs.csv exactly
  X2  metrics recomputed by hand from confusion matrices (not sklearn's f1/mcc)
  X3  leakage: no stored training index is ever a test index
  X4  Friedman chi2 and Kendall's W recomputed from the rank formula
  X5  generalisation of the MLP fix: A vs B at n = 100, 250, 500, test set NOT used
      (validation = pool minus training rows)

Output: outputs/supervisory_review/crosscheck.txt (+ x5_mlp_by_n.csv)
Run:    python thesis_lab/scripts/08_supervisory_crosscheck.py
"""
import json
import subprocess
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import chi2, rankdata
from sklearn.metrics import confusion_matrix
from sklearn.neural_network import MLPClassifier

from lab import config, data, metrics, models, splits

warnings.filterwarnings("ignore")
OUT = config.OUTPUT_DIR / "supervisory_review"
OUT.mkdir(parents=True, exist_ok=True)
PILOT = config.OUTPUT_DIR / config.PILOT_NAME
lines = []


def log(s):
    print(s)
    lines.append(s)


# X1 ── reproducibility
before = pd.read_csv(PILOT / "runs.csv")
subprocess.run([sys.executable, str(config.LAB_DIR / "scripts" / "02_run_pilot.py")],
               check=True, capture_output=True)
after = pd.read_csv(PILOT / "runs.csv")
cols = [c for c in before.columns if c != "fit_seconds"]
log(f"[{'PASS' if before[cols].equals(after[cols]) else 'FAIL'}] X1 re-run reproduces all "
    f"{len(after)} stored results exactly (timings excluded)")

# X2 + X3 ── hand metrics and leakage
idx = json.loads((PILOT / "train_indices.json").read_text())
n_ok = n_all = 0
leak_free = True
for ds in config.DATASETS:
    X, y, _ = data.load(ds)
    num, cat = data.feature_types(X)
    test = np.array(idx[ds]["test"])
    for seed in config.SEEDS:
        sub = np.array(idx[ds][f"seed_{seed}"])
        leak_free &= not set(sub) & set(test)
        for clf in models.ALL_CLASSIFIERS:
            p = models.make_pipeline(clf, num, cat, seed).fit(X.iloc[sub], y.iloc[sub])
            tn, fp, fn, tp = confusion_matrix(y.iloc[test], p.predict(X.iloc[test]), labels=[0, 1]).ravel()
            mf1 = (2 * tp / max(2 * tp + fp + fn, 1) + 2 * tn / max(2 * tn + fn + fp, 1)) / 2
            den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
            mcc = (tp * tn - fp * fn) / den if den else 0.0
            r = after[(after.dataset == ds) & (after.seed == seed) & (after.classifier == clf)].iloc[0]
            n_all += 1
            n_ok += bool(np.isclose(mf1, r.macro_f1) and np.isclose(mcc, r.mcc))
log(f"[{'PASS' if n_ok == n_all else 'FAIL'}] X2 hand-computed macro-F1 and MCC match stored values in {n_ok}/{n_all} runs")
log(f"[{'PASS' if leak_free else 'FAIL'}] X3 no training row appears in the test set (30 index sets)")

# X4 ── Friedman by formula
w = after.pivot_table(index="dataset", columns="classifier", values="macro_f1")
R = np.array([rankdata(-r) for r in w.values])
N, k = R.shape
chi = 12 * N / (k * (k + 1)) * np.sum((R.mean(0) - (k + 1) / 2) ** 2)
stored = pd.read_csv(PILOT / "analysis" / "rq1_friedman.csv").iloc[0]
log(f"[{'PASS' if np.isclose(chi, stored.chi2) else 'FAIL'}] X4 Friedman chi2 by formula {chi:.3f} "
    f"= stored {stored.chi2:.3f}; W = {chi / (N * (k - 1)):.3f}")

# X5 ── MLP fix at larger n (validation rows only)
A = dict(config.MLP_VARIANT_A)
B = {**A, "early_stopping": False}
rows = []
for ds in config.DATASETS:
    X, y, _ = data.load(ds)
    num, cat = data.feature_types(X)
    pool, _ = splits.make_test_split(y)
    for n in config.SAMPLE_SIZES:
        if n >= len(pool):
            continue
        for seed in config.SEEDS:
            sub = splits.draw_subset(y, pool, n, seed)
            val = np.setdiff1d(pool, sub)
            if len(val) < 30:            # Pima n=500 leaves only 37 rows: too few to judge
                continue
            for v, prm in {"A": A, "B": B}.items():
                pipe = models.make_pipeline("mlp", num, cat, seed)
                pipe.set_params(clf=MLPClassifier(**prm, random_state=seed)).fit(X.iloc[sub], y.iloc[sub])
                tr = metrics.score(y.iloc[sub], pipe.predict(X.iloc[sub]), pipe.predict_proba(X.iloc[sub])[:, 1])
                va = metrics.score(y.iloc[val], pipe.predict(X.iloc[val]), pipe.predict_proba(X.iloc[val])[:, 1])
                rows.append(dict(dataset=ds, n=n, seed=seed, variant=v, epochs=pipe["clf"].n_iter_,
                                 train_f1=tr["macro_f1"], val_f1=va["macro_f1"]))
x5 = pd.DataFrame(rows)
x5.to_csv(OUT / "x5_mlp_by_n.csv", index=False)
tab = x5.pivot_table(index="n", columns="variant", values=["val_f1", "train_f1", "epochs"], aggfunc="mean")
paired = x5.pivot_table(index=["dataset", "n", "seed"], columns="variant", values="val_f1")
wins = paired.assign(b_better=paired.B > paired.A).groupby(level="n")["b_better"].agg(["sum", "size"])
log("X5 MLP A vs B by training size (validation macro-F1, test set not used):")
for n in tab.index:
    log(f"     n={n}: A val {tab.loc[n, ('val_f1', 'A')]:.3f} | B val {tab.loc[n, ('val_f1', 'B')]:.3f} | "
        f"B better in {wins.loc[n, 'sum']}/{wins.loc[n, 'size']} runs | "
        f"epochs A {tab.loc[n, ('epochs', 'A')]:.0f}, B {tab.loc[n, ('epochs', 'B')]:.0f}")
holds = all(tab.loc[n, ("val_f1", "B")] >= tab.loc[n, ("val_f1", "A")] for n in tab.index)
log(f"[{'PASS' if holds else 'FLAG'}] X5 option B is at least as good as A at every training size")

(OUT / "crosscheck.txt").write_text("\n".join(lines) + "\n")
