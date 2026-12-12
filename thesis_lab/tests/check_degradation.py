"""
check_degradation.py -- proves every rule in docs/P4_DEGRADATION_PROTOCOL.md.

Run:  python thesis_lab/tests/check_degradation.py
Writes outputs/degradation_checks.txt (evidence for the appendix).
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from lab import config, data, splits
from lab.degradation import (apply_feature_corruption, apply_label_noise,
                             draw_imbalanced_subset, majority_class)

results = []


def check(claim, ok):
    results.append(f"[{'PASS' if ok else 'FAIL'}] {claim}")


def frame_hash(df):
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()


N = config.PILOT_N
for ds in config.DATASETS:
    X, y, _ = data.load(ds)
    num, cat = data.feature_types(X)
    pool, test = splits.make_test_split(y)
    test_hash_before = frame_hash(X.iloc[test]) + frame_hash(y.iloc[test].to_frame())
    sub = splits.draw_subset(y, pool, N, seed=0)
    Xs, ys = X.iloc[sub].reset_index(drop=True), y.iloc[sub].reset_index(drop=True)
    Xs_copy, ys_copy = Xs.copy(), ys.copy()

    # ── Label noise ──
    flips = {}
    ok_exact = ok_only = True
    for r in config.LABEL_NOISE_RATES:
        yn, info = apply_label_noise(ys, r, seed=0)
        changed = set(np.flatnonzero(yn.values != ys.values))
        flips[r] = changed
        ok_exact &= len(changed) == round(r * N) == info["n_flipped"]
        ok_only &= set(yn.unique()) <= {0, 1}
    check(f"{ds} label noise: exactly round(rate*n) labels flipped at every rate", ok_exact)
    check(f"{ds} label noise: labels stay binary", ok_only)
    check(f"{ds} label noise: severity 0 leaves labels unchanged", len(flips[0.0]) == 0)
    rs = config.LABEL_NOISE_RATES
    check(f"{ds} label noise: severities nested (10% ⊆ 20% ⊆ 30%)",
          all(flips[a] <= flips[b] for a, b in zip(rs, rs[1:])))
    a, _ = apply_label_noise(ys, 0.2, 0)
    b, _ = apply_label_noise(ys, 0.2, 0)
    c, _ = apply_label_noise(ys, 0.2, 1)
    check(f"{ds} label noise: same seed -> same flips; different seed -> different",
          a.equals(b) and not a.equals(c))

    # ── Class imbalance ──
    maj = majority_class(y)
    ok_size = ok_counts = ok_pool = ok_floor = ok_unique = True
    prev_min = None
    nested = True
    for ratio in config.IMBALANCE_RATIOS[N]:
        idx, info = draw_imbalanced_subset(y, pool, N, ratio, seed=0)
        yy = y.iloc[idx]
        n_min = int((yy != maj).sum())
        ok_size &= len(idx) == N
        ok_unique &= len(np.unique(idx)) == N
        ok_counts &= n_min == round(N / (ratio + 1)) and int((yy == maj).sum()) == N - n_min
        ok_pool &= np.isin(idx, pool).all() and not np.isin(idx, test).any()
        ok_floor &= n_min >= config.MIN_MINORITY
        mins = set(idx[(yy != maj).values])
        if prev_min is not None:
            nested &= mins <= prev_min           # higher ratio keeps a subset of the minority rows
        prev_min = mins
    check(f"{ds} imbalance: every subset has exactly n={N} unique rows", ok_size and ok_unique)
    check(f"{ds} imbalance: class counts match the target ratio exactly", ok_counts)
    check(f"{ds} imbalance: rows come only from the pool, never the test set", ok_pool)
    check(f"{ds} imbalance: minority >= {config.MIN_MINORITY} at every ratio", ok_floor)
    check(f"{ds} imbalance: minority rows nested across ratios", nested)

    # ── Feature corruption ──
    ok_exact = ok_labels = ok_range = ok_catvalid = ok_whole = True
    changed_cells = {}
    for r in config.FEATURE_CORRUPTION_RATES:
        Xc, info = apply_feature_corruption(Xs, num, cat, r, seed=0)
        cells = set()
        for col in num:
            diff = np.flatnonzero(~np.isclose(Xc[col].astype(float), Xs[col].astype(float)))
            # a Gaussian draw clipped/rounded can equal the original value -> "<="
            ok_exact &= len(diff) <= round(r * N)
            ok_range &= Xc[col].min() >= Xs[col].min() - 1e-9 and Xc[col].max() <= Xs[col].max() + 1e-9
            if (Xs[col] % 1 == 0).all():
                ok_whole &= bool((Xc[col] % 1 == 0).all())
            cells |= {(col, i) for i in diff}
        k_cat = round(min(r, config.CATEGORICAL_CORRUPTION_MAX) * N)
        for col in cat:
            diff = np.flatnonzero(Xc[col].values != Xs[col].values)
            if Xs[col].nunique() >= 2:
                ok_exact &= len(diff) == k_cat
            ok_catvalid &= set(Xc[col].unique()) <= set(Xs[col].unique())
            cells |= {(col, i) for i in diff}
        changed_cells[r] = cells
    check(f"{ds} corruption: exact cell counts (categorical == k; numeric <= k)", ok_exact)
    check(f"{ds} corruption: numeric values stay inside the training [min, max]", ok_range)
    check(f"{ds} corruption: whole-number columns stay whole numbers", ok_whole)
    check(f"{ds} corruption: categorical values are valid categories", ok_catvalid)
    check(f"{ds} corruption: severity 0 leaves features unchanged", len(changed_cells[0.0]) == 0)
    rs = config.FEATURE_CORRUPTION_RATES
    check(f"{ds} corruption: severities nested (10% ⊆ 20% ⊆ 30%)",
          all(changed_cells[a] <= changed_cells[b] for a, b in zip(rs, rs[1:])))
    _, _ = apply_label_noise(ys, 0.3, 0)
    Xc, _ = apply_feature_corruption(Xs, num, cat, 0.3, 0)
    check(f"{ds} corruption: deterministic for a fixed seed",
          frame_hash(Xc) == frame_hash(apply_feature_corruption(Xs, num, cat, 0.3, 0)[0]))

    # ── Global ──
    check(f"{ds}: defect functions never mutate their inputs",
          Xs.equals(Xs_copy) and ys.equals(ys_copy))
    check(f"{ds}: test set unchanged after all defect operations",
          frame_hash(X.iloc[test]) + frame_hash(y.iloc[test].to_frame()) == test_hash_before)

# Feasibility of the full grid (n = 250, 500) -- report, don't fail
infeasible = []
for ds in config.DATASETS:
    X, y, _ = data.load(ds)
    pool, _ = splits.make_test_split(y)
    for n, ratios in config.IMBALANCE_RATIOS.items():
        if ds in config.EXCLUDE_AT_N.get(n, []):
            continue                      # excluded by design (D-16)
        for ratio in ratios:
            try:
                draw_imbalanced_subset(y, pool, n, ratio, 0)
            except ValueError as e:
                infeasible.append(f"{ds} n={n} ratio={ratio}:1 -> {e}")
note = "\nInfeasible imbalance conditions in the full grid (reported, not failed):\n" + \
       ("\n".join("  " + s for s in infeasible) if infeasible else "  none")

text = "\n".join(results)
n_fail = sum("[FAIL]" in r for r in results)
summary = f"\n{len(results) - n_fail}/{len(results)} checks passed"
print(text + summary + note)
out = config.OUTPUT_DIR / "degradation_checks.txt"
out.write_text(text + summary + "\n" + note + "\n")
sys.exit(1 if n_fail else 0)
