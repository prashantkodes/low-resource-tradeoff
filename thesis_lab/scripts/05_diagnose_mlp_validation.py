"""
05_diagnose_mlp_validation.py -- MLP configuration check WITHOUT the test set.

Why this exists: 04_diagnose_mlp.py compared MLP variants on the held-out test
set. Choosing a configuration by test score is a form of leakage. This script
repeats the comparison while scoring only on VALIDATION rows:
    validation = (70% pool) minus (the n training rows of that seed)
The test set is never loaded into a model here (asserted below).

Decision rule (fixed BEFORE running, see DECISION_LOG D-11):
  1. Primary criterion: can the model fit its own training data?
     (train macro-F1, epochs actually run). This is a mechanism check.
  2. Secondary: validation macro-F1 and seed SD, to confirm the
     variant generalises and is stable.
  The test set plays no part.

Outputs: outputs/pilot_n100_clean/analysis/mlp_diagnosis_validation(.csv|_summary.csv)
Run:     python thesis_lab/scripts/05_diagnose_mlp_validation.py
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier

from lab import config, data, metrics, models, splits

warnings.filterwarnings("ignore")
base = dict(config.CLASSIFIER_PARAMS["mlp"])
VARIANTS = {
    "A_proposal (early stop, val=10 rows)": base,
    "B_no_early_stop (200 epochs)": {**base, "early_stopping": False},
    "C_early_stop + batch 16": {**base, "batch_size": 16},
    "D_no_early_stop + batch 16": {**base, "early_stopping": False, "batch_size": 16},
}

rows = []
for ds in config.DATASETS:
    X, y, _ = data.load(ds)
    num, cat = data.feature_types(X)
    pool, test = splits.make_test_split(y)
    for seed in config.SEEDS:
        sub = splits.draw_subset(y, pool, config.PILOT_N, seed)
        val = np.setdiff1d(pool, sub)
        assert len(np.intersect1d(val, test)) == 0 and len(np.intersect1d(val, sub)) == 0
        for vname, params in VARIANTS.items():
            pipe = models.make_pipeline("mlp", num, cat, seed)
            pipe.set_params(clf=MLPClassifier(**params, random_state=seed))
            pipe.fit(X.iloc[sub], y.iloc[sub])
            tr = metrics.score(y.iloc[sub], pipe.predict(X.iloc[sub]),
                               pipe.predict_proba(X.iloc[sub])[:, 1])
            va = metrics.score(y.iloc[val], pipe.predict(X.iloc[val]),
                               pipe.predict_proba(X.iloc[val])[:, 1])
            epochs = pipe["clf"].n_iter_
            rows.append({"dataset": ds, "seed": seed, "variant": vname,
                         "n_val": len(val), "epochs_run": epochs,
                         "hit_epoch_cap": epochs >= params["max_iter"],
                         "train_macro_f1": tr["macro_f1"], "val_macro_f1": va["macro_f1"]})

df = pd.DataFrame(rows)
out = config.OUTPUT_DIR / config.PILOT_NAME / "analysis" / "mlp_diagnosis_validation.csv"
df.to_csv(out, index=False)

g = df.groupby("variant")
summary = g[["epochs_run", "train_macro_f1", "val_macro_f1"]].mean()
summary["overfit_gap"] = summary["train_macro_f1"] - summary["val_macro_f1"]
summary["val_seed_sd"] = df.groupby(["variant", "dataset"])["val_macro_f1"].std() \
                           .groupby("variant").mean()
summary["runs_hit_cap"] = g["hit_epoch_cap"].sum().astype(int).astype(str) + "/" + g.size().astype(str)
print(summary.round(3).to_string())
print("\nValidation macro-F1 by dataset:")
print(df.pivot_table(index="dataset", columns="variant", values="val_macro_f1").round(3).to_string())
summary.round(4).to_csv(out.with_name("mlp_diagnosis_validation_summary.csv"))
print(f"\nSaved -> {out}")
