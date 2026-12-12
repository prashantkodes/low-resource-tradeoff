"""
01_audit_data.py -- describe every dataset BEFORE any model is trained.

Output: outputs/data_audit.csv  (goes into the thesis Methodology chapter,
"Table: Benchmark datasets as used").
Run:    python thesis_lab/scripts/01_audit_data.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from lab import config, data, splits

rows = []
for name in config.DATASETS:
    X, y, _ = data.load(name)
    num, cat = data.feature_types(X)
    pool, test = splits.make_test_split(y)
    sub = splits.draw_subset(y, pool, config.PILOT_N, seed=0)
    rows.append({
        "dataset": name,
        "rows": len(X),
        "features": X.shape[1],
        "numeric": len(num),
        "categorical": len(cat),
        "missing_cells": int(X.isna().sum().sum()),
        "positive_rate": round(y.mean(), 3),
        "pool_rows": len(pool),
        "test_rows": len(test),
        "n100_class0": int((y.iloc[sub] == 0).sum()),
        "n100_class1": int((y.iloc[sub] == 1).sum()),
    })

df = pd.DataFrame(rows)
out = config.OUTPUT_DIR / "data_audit.csv"
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print(df.to_string(index=False))
print(f"\nSaved -> {out}")
