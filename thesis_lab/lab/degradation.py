"""
degradation.py -- the three data-quality defects (Proposal §7.3).

Rules (docs/P4_DEGRADATION_PROTOCOL.md), all verified by tests/check_degradation.py:
  * applied to a COPY of the training data only; inputs are never mutated
  * EXACT severity: round(rate * n) rows / cells, not a probability
  * NESTED severities: for one seed, the damage at 10% is a subset of the damage at 20% and at 30%
  * seeded: rng = default_rng([seed, DEFECT_SALT[defect]])
  * severity 0 returns the data unchanged

Each function returns (data, info), where `info` records what was actually done.
That is the realised severity, saved with every run as proof.
"""
import numpy as np
import pandas as pd

from .config import CATEGORICAL_CORRUPTION_MAX, DEFECT_SALT, MIN_MINORITY


def _rng(seed, defect):
    return np.random.default_rng([seed, DEFECT_SALT[defect]])


# ── Defect 1: label noise ──────────────────────────────────────────────────────
def apply_label_noise(y, rate, seed):
    """Flip exactly round(rate*n) labels (0<->1), chosen uniformly at random.
    The same seed uses one permutation, so severities are nested."""
    y = pd.Series(y).copy()
    n = len(y)
    k = int(round(rate * n))
    order = _rng(seed, "label_noise").permutation(n)
    flip_pos = np.sort(order[:k])
    if k:
        y.iloc[flip_pos] = 1 - y.iloc[flip_pos]
    return y, {"intended_rate": rate, "n_flipped": k, "realised_rate": k / n,
               "flipped_positions": flip_pos.tolist()}


# ── Defect 2: class imbalance (fixed-n interpretation, D-12) ───────────────────
def majority_class(y_full):
    """The dataset's naturally larger class (ties -> class 0)."""
    counts = pd.Series(y_full).value_counts()
    return int(counts.idxmax()) if counts.iloc[0] != counts.iloc[-1] else 0


def draw_imbalanced_subset(y_full, pool_idx, n, ratio, seed):
    """Draw n rows from the pool with majority:minority = ratio:1 exactly.
    n_min = round(n / (ratio + 1)). Raises if infeasible or below MIN_MINORITY.
    Per-class permutations are fixed by seed, so higher ratios reuse the
    same rows in order (nested draws)."""
    y_full = pd.Series(y_full)
    maj = majority_class(y_full)
    n_min = int(round(n / (ratio + 1)))
    n_maj = n - n_min
    if n_min < MIN_MINORITY:
        raise ValueError(f"ratio {ratio}:1 at n={n} gives {n_min} minority < {MIN_MINORITY}")
    pool_y = y_full.iloc[pool_idx]
    maj_pool = np.asarray(pool_idx)[pool_y.values == maj]
    min_pool = np.asarray(pool_idx)[pool_y.values != maj]
    if n_maj > len(maj_pool) or n_min > len(min_pool):
        raise ValueError(f"infeasible: need {n_maj}/{n_min}, pool has {len(maj_pool)}/{len(min_pool)}")
    rng = _rng(seed, "class_imbalance")
    maj_sel = rng.permutation(maj_pool)[:n_maj]
    min_sel = rng.permutation(min_pool)[:n_min]
    idx = np.sort(np.concatenate([maj_sel, min_sel]))
    return idx, {"intended_ratio": ratio, "majority_class": maj, "n_majority": n_maj,
                 "n_minority": n_min, "realised_ratio": n_maj / n_min}


# ── Defect 3: feature corruption ───────────────────────────────────────────────
def _is_whole(s):
    v = s.dropna().to_numpy(dtype=float)
    return len(v) > 0 and np.all(np.equal(np.mod(v, 1), 0))


def apply_feature_corruption(X, num_cols, cat_cols, rate, seed):
    """Numeric: in each column, replace exactly round(rate*n) cells with draws
    from N(mean, sd) of that training column, clipped to the training [min, max]
    and rounded for whole-number columns (D-14).
    Categorical: swap exactly round(min(rate, CATEGORICAL_CORRUPTION_MAX)*n)
    cells per column to a DIFFERENT category seen in that column (D-13).
    Cell choice uses a per-column permutation fixed by seed, so severities are nested."""
    X = X.copy()
    n = len(X)
    rng = _rng(seed, "feature_corruption")
    k_num = int(round(rate * n))
    cat_rate = min(rate, CATEGORICAL_CORRUPTION_MAX)
    k_cat = int(round(cat_rate * n))
    info = {"intended_rate": rate, "numeric_cells_per_col": k_num if num_cols else 0,
            "categorical_rate": cat_rate if cat_cols else None,
            "categorical_cells_per_col": k_cat if cat_cols else 0,
            "cat_cols_skipped_single_category": []}
    # Draw the permutation and the replacement values for EVERY column, in a
    # fixed column order, even when k = 0. The random stream is then identical
    # across severities, which is what makes them nested.
    for col in list(num_cols) + list(cat_cols):
        order = rng.permutation(n)
        if col in num_cols:
            s = X[col].astype(float)
            mu, sd = s.mean(), s.std(ddof=0)
            draws = rng.normal(mu, sd if sd > 0 else 0.0, size=n)
            draws = np.clip(draws, s.min(), s.max())
            if _is_whole(s):
                draws = np.round(draws)
            pos = order[:k_num]
            vals = s.to_numpy().copy()
            vals[pos] = draws[:k_num]
            # integer columns stay integer (draws were rounded above)
            X[col] = vals.astype(X[col].dtype) if X[col].dtype.kind in "iu" else vals
        else:
            cats = pd.unique(X[col].dropna())
            u = rng.random(n)                    # drawn always, keeps the stream aligned
            if len(cats) < 2:
                if k_cat:
                    info["cat_cols_skipped_single_category"].append(col)
                continue
            pos = order[:k_cat]
            vals = X[col].to_numpy(dtype=object).copy()
            for p, ui in zip(pos, u[:k_cat]):
                others = [c for c in cats if c != vals[p]]
                vals[p] = others[int(ui * len(others))]
            X[col] = vals
    return X, info
