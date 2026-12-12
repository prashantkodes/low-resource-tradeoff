"""
check_pipeline.py -- sanity checks that PROVE the experimental controls hold.

Each check maps to a methodological claim you will make in the thesis.
Run:  python thesis_lab/tests/check_pipeline.py
Writes outputs/pipeline_checks.txt as evidence (attach to appendix).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from lab import config, data, metrics, models, splits

results = []


def check(claim, ok):
    results.append(f"[{'PASS' if ok else 'FAIL'}] {claim}")


for ds in config.DATASETS:
    X, y, _ = data.load(ds)
    pool, test = splits.make_test_split(y)
    pool2, test2 = splits.make_test_split(y)
    check(f"{ds}: test set is identical on every call (frozen)", np.array_equal(test, test2))
    check(f"{ds}: pool and test are disjoint (no leakage)", len(np.intersect1d(pool, test)) == 0)
    check(f"{ds}: pool + test cover all rows", len(pool) + len(test) == len(y))

    subs = {s: splits.draw_subset(y, pool, config.PILOT_N, s) for s in config.SEEDS}
    check(f"{ds}: every subset has exactly n={config.PILOT_N} unique rows",
          all(len(np.unique(v)) == config.PILOT_N for v in subs.values()))
    check(f"{ds}: every subset is drawn only from the pool",
          all(np.isin(v, pool).all() for v in subs.values()))
    check(f"{ds}: same seed -> same rows (reproducible)",
          np.array_equal(subs[0], splits.draw_subset(y, pool, config.PILOT_N, 0)))
    check(f"{ds}: different seeds -> different subsets",
          len({tuple(v) for v in subs.values()}) == len(config.SEEDS))
    pos = [y.iloc[v].mean() for v in subs.values()]
    check(f"{ds}: subsets keep the pool's class ratio within 1 sample",
          all(abs(p - y.iloc[pool].mean()) <= 1 / config.PILOT_N + 1e-9 for p in pos))

# Determinism: same model + seed -> identical score (one dataset, all models)
X, y, _ = data.load("pima_diabetes")
num, cat = data.feature_types(X)
pool, test = splits.make_test_split(y)
sub = splits.draw_subset(y, pool, config.PILOT_N, 0)
for clf in models.ALL_CLASSIFIERS:
    f = []
    for _ in range(2):
        p = models.make_pipeline(clf, num, cat, 0).fit(X.iloc[sub], y.iloc[sub])
        f.append(metrics.score(y.iloc[test], p.predict(X.iloc[test]),
                               p.predict_proba(X.iloc[test])[:, 1])["macro_f1"])
    check(f"determinism: {clf} gives identical macro-F1 on re-run", f[0] == f[1])

# Regularisation matches proposal Table 4
lr = models.make_classifier("logistic_regression", 0)
dt = models.make_classifier("decision_tree", 0)
rf = models.make_classifier("random_forest", 0)
xg = models.make_classifier("xgboost", 0)
ml = models.make_classifier("mlp", 0)
check("Table 4: LR L2 (l1_ratio=0), C=1.0", lr.l1_ratio == 0.0 and lr.C == 1.0)
check("Table 4: DT max_depth=4, min_samples_leaf=5", dt.max_depth == 4 and dt.min_samples_leaf == 5)
check("Table 4: RF 100 trees, depth 6, leaf 3",
      (rf.n_estimators, rf.max_depth, rf.min_samples_leaf) == (100, 6, 3))
check("Table 4: XGB depth 3, 100 trees, lr 0.1, subsample 0.8, lambda 1.0",
      (xg.max_depth, xg.n_estimators, xg.learning_rate, xg.subsample, xg.reg_lambda) == (3, 100, 0.1, 0.8, 1.0))
check("Table 4 + D-10: MLP (64,32) relu alpha=0.01 max 200 epochs, early stopping OFF",
      (ml.hidden_layer_sizes, ml.activation, ml.alpha, ml.early_stopping, ml.max_iter)
      == ((64, 32), "relu", 0.01, False, 200))
es = models.make_classifier("mlp_es", 0)
check("Robustness mlp_es == proposal Table 4 exactly (early stopping, patience 10)",
      (es.hidden_layer_sizes, es.activation, es.alpha, es.early_stopping, es.n_iter_no_change, es.max_iter)
      == ((64, 32), "relu", 0.01, True, 10, 200))

text = "\n".join(results)
n_fail = sum("[FAIL]" in r for r in results)
summary = f"\n{len(results) - n_fail}/{len(results)} checks passed"
print(text + summary)
out = config.OUTPUT_DIR / "pipeline_checks.txt"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(text + summary + "\n")
sys.exit(1 if n_fail else 0)
