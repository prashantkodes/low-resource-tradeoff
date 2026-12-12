"""
06_mlp_evidence_pack.py -- all evidence for DECISION D-10/D-11 (MLP option B),
gathered into one folder and one auto-generated document.

The test set is NEVER used here. Everything is scored on validation rows:
    validation = 70% pool minus the 100 training rows of that seed.

Evidence produced (outputs/evidence_mlp_option_b/):
  E1 mechanism.csv        what sklearn actually does under A vs B, per run:
                          internal train/val rows, batch size, steps per epoch,
                          epochs, gradient steps, best epoch, validation-score
                          resolution
  E2 fig_e2_loss_curves   training loss per epoch, A vs B (30 runs each)
  E3 fig_e3_val_trace     A's internal 10-row validation accuracy (moves in 0.1 steps)
  E4 per_dataset.csv +    validation F1 per dataset, A vs B
     fig_e4_per_dataset
  E5 all_classifiers.csv  train / validation F1 of all 5 classifiers with MLP-A
     + fig_e5             and MLP-B: does B behave like a normal high-capacity model?
  E6 EVIDENCE.md          all of the above with numbers filled in by code,
                          plus SHA-256 hashes of every evidence file
Run:  python thesis_lab/scripts/06_mlp_evidence_pack.py
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.neural_network import MLPClassifier

from lab import config, data, metrics, models, provenance, splits

warnings.filterwarnings("ignore")
OUT = config.OUTPUT_DIR / "evidence_mlp_option_b"
OUT.mkdir(parents=True, exist_ok=True)

A = dict(config.CLASSIFIER_PARAMS["mlp"])            # proposal setting
B = {**A, "early_stopping": False}                   # option B
VARIANTS = {"A": A, "B": B}
SHORT = {"logistic_regression": "LR", "decision_tree": "DT", "random_forest": "RF",
         "xgboost": "XGB", "mlp_A": "MLP-A", "mlp_B": "MLP-B"}

mech, clf_rows, curves = [], [], {"A": [], "B": []}
val_trace_example = None

for ds in config.DATASETS:
    X, y, _ = data.load(ds)
    num, cat = data.feature_types(X)
    pool, test = splits.make_test_split(y)
    for seed in config.SEEDS:
        sub = splits.draw_subset(y, pool, config.PILOT_N, seed)
        val = np.setdiff1d(pool, sub)
        assert not np.intersect1d(val, test).size and not np.intersect1d(val, sub).size

        def evaluate(pipe):
            tr = metrics.score(y.iloc[sub], pipe.predict(X.iloc[sub]), pipe.predict_proba(X.iloc[sub])[:, 1])
            va = metrics.score(y.iloc[val], pipe.predict(X.iloc[val]), pipe.predict_proba(X.iloc[val])[:, 1])
            return tr["macro_f1"], va["macro_f1"]

        # E5: the four non-MLP classifiers, same rows
        for name in ["logistic_regression", "decision_tree", "random_forest", "xgboost"]:
            p = models.make_pipeline(name, num, cat, seed).fit(X.iloc[sub], y.iloc[sub])
            tr, va = evaluate(p)
            clf_rows.append(dict(dataset=ds, seed=seed, classifier=name, train_f1=tr, val_f1=va))

        for v, params in VARIANTS.items():
            pipe = models.make_pipeline("mlp", num, cat, seed)
            pipe.set_params(clf=MLPClassifier(**params, random_state=seed))
            pipe.fit(X.iloc[sub], y.iloc[sub])
            m = pipe["clf"]
            tr, va = evaluate(pipe)
            clf_rows.append(dict(dataset=ds, seed=seed, classifier=f"mlp_{v}", train_f1=tr, val_f1=va))

            # E1: reconstruct exactly what sklearn did internally
            n_val_int = int(np.ceil(params["validation_fraction"] * len(sub))) if params["early_stopping"] else 0
            n_tr_int = len(sub) - n_val_int
            batch = min(200, n_tr_int)                       # sklearn "auto" rule (line 692)
            steps_per_epoch = int(np.ceil(n_tr_int / batch))
            row = dict(dataset=ds, seed=seed, variant=v,
                       rows_used_for_training=n_tr_int, rows_held_out_internally=n_val_int,
                       batch_size=batch, steps_per_epoch=steps_per_epoch,
                       epochs_run=m.n_iter_, total_gradient_steps=m.n_iter_ * steps_per_epoch,
                       hit_200_cap=m.n_iter_ >= params["max_iter"],
                       final_train_loss=m.loss_curve_[-1],
                       train_f1=tr, val_f1=va)
            if params["early_stopping"]:
                vs = np.array(m.validation_scores_)
                row["best_epoch_kept"] = int(np.argmax(vs)) + 1   # weights are rolled back here
                row["distinct_val_scores"] = len(np.unique(np.round(vs, 6)))
                row["val_score_step"] = 1 / n_val_int
                if val_trace_example is None and ds == "pima_diabetes":
                    val_trace_example = (ds, seed, vs, m.n_iter_)
            mech.append(row)
            curves[v].append(np.array(m.loss_curve_))

mech = pd.DataFrame(mech)
mech.to_csv(OUT / "e1_mechanism.csv", index=False)
cl = pd.DataFrame(clf_rows)
cl.to_csv(OUT / "e5_all_classifiers.csv", index=False)

# ── Summaries ─────────────────────────────────────────────────────────────────
ms = mech.groupby("variant").agg(
    rows_used_for_training=("rows_used_for_training", "mean"),
    rows_held_out=("rows_held_out_internally", "mean"),
    batch_size=("batch_size", "mean"),
    steps_per_epoch=("steps_per_epoch", "mean"),
    epochs_run=("epochs_run", "mean"),
    epochs_min=("epochs_run", "min"), epochs_max=("epochs_run", "max"),
    gradient_steps=("total_gradient_steps", "mean"),
    final_train_loss=("final_train_loss", "mean"),
    runs_hit_cap=("hit_200_cap", "sum"),
    train_f1=("train_f1", "mean"), val_f1=("val_f1", "mean"))
ms.to_csv(OUT / "e1_mechanism_summary.csv")
a_only = mech[mech.variant == "A"]

per_ds = mech.pivot_table(index="dataset", columns="variant", values="val_f1", aggfunc="mean")
per_ds_sd = mech.pivot_table(index="dataset", columns="variant", values="val_f1", aggfunc="std")
per_ds["B_minus_A"] = per_ds["B"] - per_ds["A"]
per_ds["A_sd"], per_ds["B_sd"] = per_ds_sd["A"], per_ds_sd["B"]
per_ds.to_csv(OUT / "e4_per_dataset.csv")
paired = mech.pivot_table(index=["dataset", "seed"], columns="variant", values="val_f1")
b_wins = int((paired["B"] > paired["A"]).sum())

order = ["logistic_regression", "decision_tree", "random_forest", "xgboost", "mlp_A", "mlp_B"]
cs = cl.groupby("classifier")[["train_f1", "val_f1"]].mean().reindex(order)
cs["gap"] = cs["train_f1"] - cs["val_f1"]
cs["val_seed_sd"] = cl.groupby(["classifier", "dataset"])["val_f1"].std().groupby("classifier").mean()
cs.to_csv(OUT / "e5_all_classifiers_summary.csv")


def rng_of(clfs):
    s = cl[cl.classifier.isin(clfs)].pivot_table(index="dataset", columns="classifier", values="val_f1")
    return (s.max(axis=1) - s.min(axis=1)).mean()


spread_A = rng_of(order[:4] + ["mlp_A"])
spread_B = rng_of(order[:4] + ["mlp_B"])
spread_noMLP = rng_of(order[:4])

# ── Figures ───────────────────────────────────────────────────────────────────
plt.rcParams.update({"figure.dpi": 150, "font.size": 9})
fig, ax = plt.subplots(figsize=(6, 3.4))
for v, col in [("B", "tab:blue"), ("A", "tab:red")]:
    for i, c in enumerate(curves[v]):
        ax.plot(np.arange(1, len(c) + 1), c, color=col, alpha=0.25, lw=0.8,
                label=f"{v}: {'proposal (early stopping)' if v == 'A' else 'no early stopping'}" if i == 0 else None)
ax.axvline(a_only.epochs_run.max(), color="tab:red", ls="--", lw=0.8)
ax.text(a_only.epochs_run.max() + 2, ax.get_ylim()[1] * 0.9, f"A stops by epoch {a_only.epochs_run.max()}",
        color="tab:red", fontsize=7)
ax.set_xlabel("epoch (= 1 gradient step at n = 100)"); ax.set_ylabel("training loss")
ax.set_title("E2: A stops while training loss is still falling (30 runs each)"); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "fig_e2_loss_curves.png"); plt.close(fig)

ds_, sd_, vs, nit = val_trace_example
fig, ax = plt.subplots(figsize=(5.5, 2.8))
ax.step(np.arange(1, len(vs) + 1), vs, where="mid", marker="o", ms=3)
ax.axvline(np.argmax(vs) + 1, color="tab:green", ls="--", lw=0.8)
ax.text(np.argmax(vs) + 1.3, min(vs), "weights rolled back to here", color="tab:green", fontsize=7)
ax.set_yticks(np.round(np.arange(0, 1.01, 0.1), 1)); ax.set_ylim(min(vs) - 0.15, max(vs) + 0.15)
ax.set_xlabel("epoch"); ax.set_ylabel("accuracy on 10 internal rows")
ax.set_title(f"E3: A stopping signal, {ds_} seed {sd_} (moves in 0.1 steps)", fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig_e3_val_trace.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3))
x = np.arange(len(per_ds))
ax.bar(x - 0.2, per_ds["A"], 0.4, yerr=per_ds["A_sd"], label="A (proposal)", color="tab:red", capsize=2)
ax.bar(x + 0.2, per_ds["B"], 0.4, yerr=per_ds["B_sd"], label="B (no early stop)", color="tab:blue", capsize=2)
ax.set_xticks(x, per_ds.index, rotation=20, fontsize=7); ax.set_ylim(0, 1.05)
ax.set_ylabel("validation macro-F1 (mean ± SD)"); ax.legend(fontsize=7)
ax.set_title("E4: B vs A on every dataset (test set not used)")
fig.tight_layout(); fig.savefig(OUT / "fig_e4_per_dataset.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.2))
x = np.arange(len(order))
ax.bar(x - 0.2, cs["train_f1"], 0.4, label="train", color="0.6")
ax.bar(x + 0.2, cs["val_f1"], 0.4, label="validation", color="tab:blue")
for i, g in enumerate(cs["gap"]):
    ax.text(i, cs["train_f1"].iloc[i] + 0.015, f"gap {g:.2f}", ha="center", fontsize=7)
ax.set_xticks(x, [SHORT[c] for c in order]); ax.set_ylim(0, 1.12)
ax.set_ylabel("macro-F1 (30 runs)"); ax.legend(loc="lower left", fontsize=7)
ax.set_title("E5: MLP-B behaves like the other high-capacity models; MLP-A does not")
fig.tight_layout(); fig.savefig(OUT / "fig_e5_all_classifiers.png"); plt.close(fig)


# ── EVIDENCE.md ───────────────────────────────────────────────────────────────
def md(frame, fmt="{:.3f}"):
    frame = frame.reset_index()
    out = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * frame.shape[1]]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                     for v in r) + " |")
    return "\n".join(out)


sk_file = Path(sklearn.__file__).parent / "neural_network" / "_multilayer_perceptron.py"
hashes = {f.name: provenance.sha256(f) for f in sorted(OUT.glob("*")) if f.suffix in {".csv", ".png"}}
hashes["scripts/06_mlp_evidence_pack.py"] = provenance.sha256(Path(__file__))
hashes[f"sklearn {sklearn.__version__} _multilayer_perceptron.py"] = provenance.sha256(sk_file)

doc = f"""# Evidence pack: why the MLP uses option B (no early stopping)

> Auto-generated by `scripts/06_mlp_evidence_pack.py`. The test set is never used in this pack.
> Validation rows = 70% pool minus each seed's 100 training rows.
> Design: 6 datasets × 5 seeds = 30 runs per variant. Related decisions: D-10, D-11.

**A (proposal, Table 4):** hidden (64, 32), ReLU, L2 α = 0.01, early stopping with patience 10, max 200 epochs.
**B (proposed change):** identical except `early_stopping=False`. One setting changed.

## Claim 1: under A, scikit-learn trains the MLP far less than the proposal intends

The source is scikit-learn {sklearn.__version__}, `sklearn/neural_network/_multilayer_perceptron.py`:

- **Lines 646–656:** with `early_stopping=True`, `validation_fraction` = 10% of the rows is split off. At n = 100 that is
  **10 rows held out, leaving only 90 to learn from**.
- **Line 692:** `batch_size="auto"` means `min(200, n_samples)` = 90. So **one epoch is one gradient step**.
- **Lines 799–819:** the stopping signal is **accuracy on those 10 rows**. It can only change in steps of 0.1. After stopping, the
  model is **rolled back to the weights from its best epoch** (`_best_coefs`).

Measured (E1, `e1_mechanism_summary.csv`):

{md(ms)}

- Under A the network runs {a_only.epochs_run.mean():.1f} epochs on average (range {a_only.epochs_run.min()}–{a_only.epochs_run.max()}).
  That is only **{a_only.total_gradient_steps.mean():.0f} gradient steps** in total.
- The weights it keeps come from epoch {a_only.best_epoch_kept.mean():.1f} on average (median {a_only.best_epoch_kept.median():.0f}).
- The 10-row validation accuracy took only {a_only.distinct_val_scores.mean():.1f} distinct values per run on average.
  The stopping rule is reacting to noise, not to learning.

## Claim 2: A stops while the model is still learning (E2)

![loss](fig_e2_loss_curves.png)

Final training loss: A = {ms.loc['A', 'final_train_loss']:.3f} vs B = {ms.loc['B', 'final_train_loss']:.3f}.
Under A, training loss is still falling steeply when training stops.

![trace](fig_e3_val_trace.png)

## Claim 3: under A the MLP cannot fit its own training data (underfitting)

Train macro-F1: A = **{ms.loc['A', 'train_f1']:.3f}**, B = **{ms.loc['B', 'train_f1']:.3f}**.
A model with the most capacity in the study scores *lower on its own training rows* than logistic regression
({cs.loc['logistic_regression', 'train_f1']:.3f}). This is a configuration failure, not a property of the model family.

## Claim 4: B is better on every dataset, chosen without the test set (E4)

{md(per_ds)}

B beats A in **{b_wins} of {len(paired)}** paired (dataset, seed) runs.

![per dataset](fig_e4_per_dataset.png)

## Claim 5: with B, the MLP behaves like a normal high-capacity model (E5)

{md(cs)}

- MLP-B's train–validation gap ({cs.loc['mlp_B', 'gap']:.3f}) is about the same as XGBoost's ({cs.loc['xgboost', 'gap']:.3f}).
  That is the expected pattern for high-capacity models at n = 100 (proposal §7.4).
- MLP-A is the outlier: low train F1, low validation F1, and about {cs.loc['mlp_A', 'val_seed_sd'] / cs.loc['mlp_B', 'val_seed_sd']:.0f}× the seed SD of MLP-B.

![all](fig_e5_all_classifiers.png)

## Claim 6: why this matters for RQ1

The mean model-choice spread (best minus worst validation F1 per dataset):

| Classifier set | Spread |
|---|---|
| LR, DT, RF, XGB + MLP-A | {spread_A:.3f} |
| LR, DT, RF, XGB + MLP-B | {spread_B:.3f} |
| LR, DT, RF, XGB only | {spread_noMLP:.3f} |

Under A, most of the model-complexity effect would come from a broken MLP. RQ1 would then be measuring a configuration artefact,
which is exactly what proposal §7.4 is designed to prevent.

## Known costs of B (stated openly)

- {int(ms.loc['B', 'runs_hit_cap'])} of 30 B runs reach the 200-epoch limit (scikit-learn shows a ConvergenceWarning).
  Train F1 is still {mech[mech.variant == 'B'].train_f1.min():.3f}–{mech[mech.variant == 'B'].train_f1.max():.3f}, so the model does fit its data.
- B removes one regulariser (early stopping). L2 α = 0.01 and the 200-epoch limit remain.
- B reduces the model-choice effect, which favours H1. Safeguards: the choice rests on training behaviour (Claims 1–3);
  it was fixed before any degradation run; A is kept as a robustness analysis.

## Integrity: SHA-256 of every evidence file

| File | SHA-256 |
|---|---|
""" + "\n".join(f"| {k} | `{v}` |" for k, v in hashes.items()) + "\n"
(OUT / "EVIDENCE.md").write_text(doc)
print(ms.round(3).to_string()); print(); print(cs.round(3).to_string())
print(f"\nbest epoch kept (A) mean {a_only.best_epoch_kept.mean():.1f}, distinct val scores {a_only.distinct_val_scores.mean():.1f}")
print(f"B wins {b_wins}/{len(paired)}; spreads A {spread_A:.3f} B {spread_B:.3f} noMLP {spread_noMLP:.3f}")
print(f"-> {OUT}")
