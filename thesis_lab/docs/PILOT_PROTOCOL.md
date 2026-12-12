# Pilot protocol: n = 100, clean data (no degradation)

Write the protocol before you run anything. Changes made after running go in DECISION_LOG.md.
This prevents "choose the analysis after seeing the results", which examiners look for.

## 1. Purpose

1. Confirm that the whole pipeline works end to end, reproducibly, on all 6 datasets.
2. Measure the **clean baseline** (severity 0). Every later degradation effect is measured against it.
3. Answer the **model-complexity half of RQ1**: how much does F1 change from model choice alone?
4. Find configuration problems now, before the full experiment multiplies them by ~1,000 conditions.

## 2. What the clean pilot can and cannot say about each RQ

| RQ | What this pilot gives | What needs degradation (next phases) |
|---|---|---|
| RQ1: data quality vs model complexity | Size of the model-choice effect (Friedman, Kendall's W, F1 spread) | Size of the defect effect, then a direct comparison of the two |
| RQ2: interaction | Severity-0 intercept: overfitting gap and seed instability per classifier | The slope: does F1 fall faster for complex models as severity rises? |
| RQ3: defect ranking | Reference F1 for each (dataset, classifier) | The penalty for each defect and its ranking |

## 3. Design

| Factor | Levels | Fixed or varied |
|---|---|---|
| Dataset | 6 (Table 1) | varied (blocking factor) |
| Training size n | 100 | fixed |
| Defect | none | fixed |
| Classifier | LR, DT, RF, XGB, MLP (Table 4 settings) | varied (treatment) |
| Seed | 0–4. Controls which training rows are drawn and the model's internal randomness | varied (replication) |
| Test set | 30% stratified, seed 42 | fixed forever |

6 × 5 × 5 = **150 runs**.

## 4. Measures

Primary: macro-F1. Secondary: MCC, balanced accuracy, AUC-ROC.
Every metric is also computed on the training rows, to get the overfitting gap.

## 5. Analysis plan (fixed in advance)

- Friedman test across the 5 classifiers. Primary blocks = datasets (N = 6). Secondary blocks = dataset × seed (N = 30).
- Nemenyi post-hoc test if p < 0.05. Kendall's W as the effect size.
- Model-choice spread = best − worst mean F1 for each dataset.
- Overfitting gap and seed SD by complexity rank (descriptive only, since k = 5).

## 6. Success criteria for the pilot

- [x] All control checks pass (`outputs/pipeline_checks.txt`: 58/58)
- [x] Every run finishes, with no NaN metrics
- [x] Re-running gives identical numbers (determinism check)
- [ ] No classifier behaves in a way that suggests misconfiguration → **FAILED for MLP, see D-10**
