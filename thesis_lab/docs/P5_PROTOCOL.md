# P5 protocol: degradation pilot at n = 100 (pre-registered analysis plan)

Written on 2026-12-12, **before** any degradation run. The decisions applied are D-10 (MLP option B), D-12, D-13 (categorical corruption up to 30%) and D-15.
Any analysis added after seeing the results must be labelled **exploratory** in the report.

## 1. Design

| Factor | Levels |
|---|---|
| Datasets | 6 (blocks) |
| n | 100 |
| Seeds | 0–4 |
| Classifiers (complexity axis) | LR, DT, RF, XGB, MLP (option B) |
| Robustness classifier | `mlp_es` (proposal option A). Reported separately and never part of the main tests. |
| Conditions | clean (natural ratio) · label noise 10/20/30% · feature corruption 10/20/30% · imbalance 1:1, 2:1, 4:1 |

10 conditions × 6 classifiers × 6 datasets × 5 seeds = **1,800 runs**.
Label noise and feature corruption are applied to the **same** clean stratified subset for each seed. Imbalance sets are drawn from the pool at fixed n (D-12).
The realised severity is stored with every run.

## 2. Outcome and references

- Primary outcome: macro F1 on the frozen test set. MCC, balanced accuracy and AUC are recorded as secondary outcomes.
- **Penalty** ΔF1 = F1(reference) − F1(condition), paired on the same dataset, seed and classifier.
  - Reference for label noise and feature corruption: the clean subset (severity 0).
  - Reference for imbalance: **1:1 balanced** (primary); the clean natural-ratio subset (secondary, R5).
- "Maximum severity" at n = 100 means: label noise 30%, feature corruption 30%, imbalance 4:1.

## 3. Analysis plan, fixed in advance

### RQ1: data quality vs model complexity (aggregate impact)

1. **Variance shares (primary).** For each dataset and defect, the balanced table is severity (4 levels including the reference) × classifier (5) × seed (5).
   Compute η² for severity, classifier, their interaction, and residual (seed), using a two-way sum-of-squares decomposition.
   Report the mean across datasets. **H1 is supported for a defect if η²(severity) > η²(classifier) in the mean and in at least 4 of 6 datasets.**
2. **Effect magnitude in F1 points.** Q = mean ΔF1 at maximum severity, averaged over classifiers. M = the clean model-choice spread (best − worst classifier).
   Compare Q with M across the 6 datasets using a Wilcoxon signed-rank test (with N = 6, exact two-sided p ≥ 0.031, so the test is indicative only).
3. **Friedman effect sizes.** W_quality comes from a Friedman test across severity levels (blocks = datasets, seed-averaged), computed per classifier and then averaged.
   W_model comes from a Friedman test across classifiers (blocks = datasets), computed per severity level and then averaged.

### RQ2: interaction (do complex models degrade faster?)

1. For each dataset, seed, classifier and defect, compute the OLS slope of F1 on severity (x = rate for noise and corruption; x = log₂(ratio) for imbalance).
2. Run a Friedman test across the 5 classifiers on seed-averaged slopes (blocks = datasets), with Kendall's W.
3. Compute Spearman ρ between complexity rank and mean slope (descriptive, k = 5).
4. The interaction η² from RQ1.1.
5. **H2 is supported for a defect if slopes become steeper (more negative) with complexity (ρ ≤ −0.7) and the Friedman test is significant.**

### RQ3: ranking of defect types

1. Rank the defects by mean ΔF1 at matched **severity index**: level 1 (10% / 10% / 2:1) and level 2 (30% / 30% / 4:1), the latter as primary.
   These levels are not the same physical amount of damage. This caveat must be stated.
2. Friedman test across the 3 defects (blocks = datasets), per classifier and pooled.
3. Consistency of the ranking across model families: Kendall's W, with the 5 classifiers as "judges" ranking the 3 defects. **The ranking "holds across model families" if W ≥ 0.7.**

### Robustness

Repeat RQ1.1 and RQ2.3 with `mlp_es` in place of `mlp`, and report whether any conclusion changes.

### Multiplicity

The tests are exploratory at pilot scale (n = 100 only). No correction is applied beyond Nemenyi, but the number of tests is reported.
The confirmatory analysis is P6 (all n).

---

## Addendum for P6 (full grid, n = 100 / 250 / 500), fixed 2026-12-12 before the n = 250 and 500 runs

1. **The same analysis is run at each n.** Primary analyses use the **severity levels common to all n**: label noise 0–30%, feature corruption 0–30%, imbalance 1:1, 2:1 and 4:1. "Maximum severity" therefore means 30% / 30% / 4:1 at every n, so verdicts are comparable across sizes.
2. **Extended imbalance** (6:1 at n = 250 and 500; 8:1 at n = 500) is reported as a secondary dose–response only (the drop versus 1:1).
3. **Pima is excluded at n = 500** (D-16), which leaves 5 blocks at that size. The n = 500 Friedman tests have N = 5.
4. **Cross-n questions:**
   - (a) Does each H1, H2 and RQ3 verdict hold at every n? The verdict counts as **robust** if it is the same at all three sizes.
   - (b) Does the data-quality share η²(severity) − η²(classifier) change with n? This is reported descriptively for each defect, with a Spearman ρ against n over the 3 levels × 6 datasets.
   - (c) Does the gap between data-quality and model-choice effects grow or shrink as n increases? This is the RQ1 "low-resource" component.
5. Any analysis beyond these is labelled exploratory.
