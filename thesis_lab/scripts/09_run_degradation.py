"""
09_run_degradation.py -- degradation experiment runner (P5 pilot; reused for P6).

For each dataset x seed:
  clean stratified subset  -> 'none' (reference) + label noise + feature corruption
  pool                     -> class imbalance subsets at fixed n
and every condition x classifier (5 main + robustness mlp_es) is trained and
scored on the frozen clean test set.

Usage:  python thesis_lab/scripts/09_run_degradation.py            # n = 100 (P5)
        python thesis_lab/scripts/09_run_degradation.py 100 250 500 # full grid (P6)
Outputs: outputs/degradation_n{n}/runs.csv, train_indices.json, manifest.json
"""
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from lab import config, data, metrics, models, provenance, splits
from lab.degradation import (apply_feature_corruption, apply_label_noise,
                             draw_imbalanced_subset)

warnings.filterwarnings("ignore", category=UserWarning)   # incl. ConvergenceWarning (counted below)
CLASSIFIERS = models.ALL_CLASSIFIERS + models.ROBUSTNESS


def conditions(X, y, num, cat, pool, n, seed):
    """Yield (defect, severity, X_train, y_train, realised-info, row indices)."""
    sub = splits.draw_subset(y, pool, n, seed)
    Xs, ys = X.iloc[sub].reset_index(drop=True), y.iloc[sub].reset_index(drop=True)
    yield "none", 0.0, Xs, ys, {}, sub
    for r in config.LABEL_NOISE_RATES[1:]:
        yn, info = apply_label_noise(ys, r, seed)
        yield "label_noise", r, Xs, yn, {"realised": info["realised_rate"]}, sub
    for r in config.FEATURE_CORRUPTION_RATES[1:]:
        Xc, info = apply_feature_corruption(Xs, num, cat, r, seed)
        changed = [(Xc[c] != Xs[c]).mean() for c in Xs.columns]
        yield "feature_corruption", r, Xc, ys, {"realised": sum(changed) / len(changed)}, sub
    for ratio in config.IMBALANCE_RATIOS[n]:
        idx, info = draw_imbalanced_subset(y, pool, n, ratio, seed)
        yield ("class_imbalance", float(ratio), X.iloc[idx].reset_index(drop=True),
               y.iloc[idx].reset_index(drop=True), {"realised": info["realised_ratio"]}, idx)


def run(n, seeds=None, tag=""):
    seeds = seeds if seeds is not None else config.SEEDS
    out = config.OUTPUT_DIR / f"degradation_n{n}{tag}"
    out.mkdir(parents=True, exist_ok=True)
    rows, indices, files, t0 = [], {}, [], time.time()
    for ds in config.DATASETS:
        if ds in config.EXCLUDE_AT_N.get(n, []):
            print(f"{ds}: excluded at n={n} (D-16)")
            continue
        X, y, info = data.load(ds)
        files += info["files"]
        num, cat = data.feature_types(X)
        pool, test = splits.make_test_split(y)
        Xt, yt = X.iloc[test], y.iloc[test]
        indices[ds] = {}
        for seed in seeds:
            for defect, sev, Xtr, ytr, real, idx in conditions(X, y, num, cat, pool, n, seed):
                indices[ds][f"seed{seed}_{defect}_{sev}"] = [int(i) for i in idx]
                for clf in CLASSIFIERS:
                    pipe = models.make_pipeline(clf, num, cat, seed)
                    with warnings.catch_warnings(record=True) as w:
                        warnings.simplefilter("always")
                        pipe.fit(Xtr, ytr)
                    conv_warn = any("converge" in str(x.message).lower() for x in w)
                    te = metrics.score(yt, pipe.predict(Xt), pipe.predict_proba(Xt)[:, 1])
                    tr = metrics.score(ytr, pipe.predict(Xtr), pipe.predict_proba(Xtr)[:, 1])
                    rows.append({"dataset": ds, "n": n, "seed": seed, "defect": defect,
                                 "severity": sev, "realised_severity": real.get("realised", 0.0),
                                 "classifier": clf, "complexity_rank": config.COMPLEXITY_RANK.get(clf, -1),
                                 "train_pos_rate": float(ytr.mean()), "convergence_warning": conv_warn,
                                 **te, **{f"train_{k}": v for k, v in tr.items()}})
            print(f"n={n} {ds:18s} seed={seed} done ({len(rows)} runs)")
    df = pd.DataFrame(rows)
    df.to_csv(out / "runs.csv", index=False)
    (out / "train_indices.json").write_text(json.dumps(indices))
    man = provenance.build_manifest(files)
    man.update(n_runs=len(df), wall_seconds=round(time.time() - t0, 1))
    provenance.write_json(man, out / "manifest.json")
    print(f"n={n}: {len(df)} runs in {man['wall_seconds']} s -> {out}")


if __name__ == "__main__":
    # optional "--seeds K": run seeds 0..K-1 into outputs/degradation_n{n}_seeds{K}/ (P8 part B)
    args, k = sys.argv[1:], None
    if "--seeds" in args:
        i = args.index("--seeds"); k = int(args[i + 1]); del args[i:i + 2]
    for n in [int(a) for a in args] or [config.PILOT_N]:
        run(n, list(range(k)) if k else None, f"_seeds{k}" if k else "")
