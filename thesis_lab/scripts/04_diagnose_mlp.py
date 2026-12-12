"""
04_diagnose_mlp.py -- why does the MLP underfit at n = 100?

Hypothesis: with early_stopping=True, sklearn holds out validation_fraction=0.1
of 100 rows = 10 validation rows, and with batch_size=min(200, n) there is only
ONE gradient step per epoch. Validation accuracy on 10 rows moves in 0.1 jumps,
so "no improvement for 10 epochs" fires after ~11-20 steps: the network barely trains.

This script does not change config.py. It compares the proposal setting against
variants and saves the evidence to outputs/pilot_n100_clean/analysis/mlp_diagnosis.csv.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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
        for vname, params in VARIANTS.items():
            pipe = models.make_pipeline("mlp", num, cat, seed)
            pipe.set_params(clf=MLPClassifier(**params, random_state=seed))
            pipe.fit(X.iloc[sub], y.iloc[sub])
            te = metrics.score(y.iloc[test], pipe.predict(X.iloc[test]),
                               pipe.predict_proba(X.iloc[test])[:, 1])
            tr = metrics.score(y.iloc[sub], pipe.predict(X.iloc[sub]),
                               pipe.predict_proba(X.iloc[sub])[:, 1])
            rows.append({"dataset": ds, "seed": seed, "variant": vname,
                         "epochs_run": pipe["clf"].n_iter_,
                         "train_macro_f1": tr["macro_f1"], "test_macro_f1": te["macro_f1"]})

df = pd.DataFrame(rows)
out = config.OUTPUT_DIR / config.PILOT_NAME / "analysis" / "mlp_diagnosis.csv"
df.to_csv(out, index=False)
summary = df.groupby("variant")[["epochs_run", "train_macro_f1", "test_macro_f1"]].mean()
summary["test_seed_sd"] = df.groupby(["variant", "dataset"])["test_macro_f1"].std() \
                            .groupby("variant").mean()
print(summary.round(3).to_string())
summary.round(4).to_csv(out.with_name("mlp_diagnosis_summary.csv"))
print(f"\nSaved -> {out}")
