"""
02_run_pilot.py -- Pilot experiment: n = 100, CLEAN data (no degradation).

Design: 6 datasets x 5 seeds x 5 classifiers = 150 runs.
For every run we record TEST metrics (the result) and TRAIN metrics
(to measure overfitting, the baseline for RQ2).

Outputs (outputs/pilot_n100_clean/):
  runs.csv            one row per run  <- the raw evidence
  train_indices.json  exact row ids used for every (dataset, seed)
  manifest.json       code/data hashes, package versions, config
Run:    python thesis_lab/scripts/02_run_pilot.py
"""
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from lab import config, data, metrics, models, provenance, splits

warnings.filterwarnings("ignore", category=UserWarning)

OUT = config.OUTPUT_DIR / config.PILOT_NAME
OUT.mkdir(parents=True, exist_ok=True)

rows, indices, data_files = [], {}, []
t_start = time.time()

for ds in config.DATASETS:
    X, y, info = data.load(ds)
    data_files += info["files"]
    num, cat = data.feature_types(X)
    pool, test = splits.make_test_split(y)
    X_test, y_test = X.iloc[test], y.iloc[test]
    indices[ds] = {"test": test.tolist()}

    for seed in config.SEEDS:
        sub = splits.draw_subset(y, pool, config.PILOT_N, seed)
        indices[ds][f"seed_{seed}"] = sub.tolist()
        X_tr, y_tr = X.iloc[sub], y.iloc[sub]

        for clf in models.ALL_CLASSIFIERS:
            pipe = models.make_pipeline(clf, num, cat, seed)
            t0 = time.perf_counter()
            pipe.fit(X_tr, y_tr)
            fit_s = time.perf_counter() - t0

            te = metrics.score(y_test, pipe.predict(X_test), pipe.predict_proba(X_test)[:, 1])
            tr = metrics.score(y_tr, pipe.predict(X_tr), pipe.predict_proba(X_tr)[:, 1])

            rows.append({
                "experiment": config.PILOT_NAME,
                "dataset": ds, "n_train": len(sub), "n_test": len(test),
                "train_pos": int(y_tr.sum()),
                "defect_type": "none", "severity": 0.0,
                "classifier": clf, "complexity_rank": config.COMPLEXITY_RANK[clf],
                "seed": seed, "fit_seconds": round(fit_s, 4),
                **te,
                **{f"train_{k}": v for k, v in tr.items()},
            })
        print(f"{ds:18s} seed={seed} done")

df = pd.DataFrame(rows)
df.to_csv(OUT / "runs.csv", index=False)
provenance.write_json(indices, OUT / "train_indices.json")
manifest = provenance.build_manifest(data_files)
manifest["n_runs"] = len(df)
manifest["wall_seconds"] = round(time.time() - t_start, 1)
provenance.write_json(manifest, OUT / "manifest.json")

print(f"\n{len(df)} runs in {manifest['wall_seconds']} s -> {OUT}")
