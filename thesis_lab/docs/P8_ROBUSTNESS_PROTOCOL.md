# P8 protocol: robustness checks (fixed 2026-12-12, before any P8 run)

## Part A: constrained grid search (proposal §7.4)

The proposal promised "a constrained grid search … applied to two classifiers on one dataset to verify that broad conclusions are not unduly sensitive to the specific regularization values chosen".

### Choices, with reasons

| Choice | Value | Reason |
|---|---|---|
| Classifiers | **XGBoost and MLP** | The two most complex models. The H2 verdict (label noise, n ≥ 250) rests on them, and the MLP has already been shown to be sensitive to its configuration (Section 5.3). |
| Dataset | **MAGIC Gamma** | Present at every n (unlike Pima). Not at the performance ceiling (unlike Mushroom). It has the largest pool, so subsets differ between seeds, and it is the dataset where XGB and MLP are best on clean data, so their settings matter most there. |
| XGB grid | max_depth ∈ {2, **3**, 5} × reg_lambda ∈ {0.1, **1**, 10} | One step below and above the Table 4 values (bold) on the two main regularisation levers. Everything else follows Table 4. |
| MLP grid | alpha ∈ {0.001, **0.01**, 0.1} × max_iter ∈ {100, **200**, 400} | The L2 penalty, and the epoch budget, which acts as implicit regularisation now that early stopping is off. 75% of MLP runs hit the 200-epoch cap, so 400 tests whether more training changes anything. |
| Conditions | All n, all seeds 0–4, all degradation levels | Same as the main design; the analysis uses the common levels (P6 addendum). |

That is 2 classifiers × 9 settings × 33 conditions × 5 seeds = **2,970 fits**.

### What is checked (on MAGIC Gamma, at each n)

For each grid setting, the setting replaces its classifier in the five-classifier set (the other four come from the main runs). The **per-dataset** quantities used by the main analysis are then recomputed:

- **R1 (RQ1):** for each defect, is η²(severity) > η²(classifier)?
- **R2 (RQ2):** for each defect, the sign of the Spearman ρ between complexity rank and slope (that is, whether complex models degrade faster on this dataset).
- **R3 (RQ3):** the ordering of the three defect drops at maximum common severity.

**Decision rule:** conclusions are "not unduly sensitive" to regularisation if each of R1–R3 matches the Table 4 result in **at least 7 of the 9 settings** for both classifiers, at every n.
A **tuned** setting is also reported for each n: the setting with the best mean macro F1 on clean data, scored on validation rows (the pool minus the training rows; never the test set). The R1–R3 results for this tuned setting are given as well.

## Part B: 20-seed stability check (addition; not in the proposal)

The main design uses 5 seeds. Seed-to-seed variation is largest at n = 100, so the n = 100 degradation experiment is repeated with **20 seeds (0–19)**: 6 datasets × 10 conditions × 6 classifiers × 20 = **7,200 fits**. Seeds 0–4 must reproduce the existing runs exactly. The full pre-registered analysis (script 10) is then re-run.

**Decision rule:** the n = 100 conclusions are stable if every H1, H2 and RQ3 verdict is the same with 20 seeds as with 5.
