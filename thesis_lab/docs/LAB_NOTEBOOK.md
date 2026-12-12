# Lab notebook

Add a dated entry every time you work on the thesis: what you ran, what you saw, and what you decided.
Five minutes a day. When you write the dissertation in November, this is your memory.

---

## 2026-12-12: Clean pilot, n = 100

**Ran:** `01_audit_data.py` → `tests/check_pipeline.py` (58/58 pass) → `02_run_pilot.py` (150 runs, 5.4 s) → `03_analyze_pilot.py` → `04_diagnose_mlp.py`.

**Saw:**
- Clean macro-F1 by classifier: LR 0.783, DT 0.743, RF 0.775, XGB 0.780, MLP 0.615.
- Model choice matters significantly: Friedman p = 0.0014 with blocks = datasets, W = 0.74. **But** the spread (0.179 on average) comes almost entirely from the MLP. Without the MLP, the best-to-worst spread is ~0.05.
- The MLP underfits (train F1 0.66). Diagnosis: early stopping on 10 validation rows at one gradient step per epoch. With early stopping off, the MLP reaches test F1 0.78.
- XGBoost almost memorises the training rows (train F1 0.995, overfitting gap 0.215) yet matches LR on the test set.
- Mushroom is near the ceiling (~0.96). There is little room to see any further gain there. That is fine for measuring degradation drops.
- MCC, balanced accuracy and macro-F1 agree almost perfectly (Spearman ≥ 0.985). AUC agrees less (~0.9).

**Decided:** see DECISION_LOG D-01 … D-09. D-10 (MLP) is open and needs a supervisor decision.

**Next:** settle D-10 → re-run the pilot → build the degradation module, one defect type at a time, each with its own checks.

---

## 2026-12-12 (later): MLP check without the test set

**Ran:** `05_diagnose_mlp_validation.py`. It scores the 4 MLP variants on pool rows not used for training. The test set is never used.

**Saw:**
- The ranking is identical to the test-based check. B: val F1 0.779 vs A: 0.619.
- B is best or tied on all 6 datasets.
- 22 of 30 B runs reach the 200-epoch limit, but train F1 is ≥ 0.975 everywhere.

**Decided:** D-11. The supervisor note is updated with the validation table and my answers to the questions I expect. Proposal to the supervisor: B as the main setting, A as a robustness appendix.

---

## 2026-12-12 (later): Evidence pack for MLP option B

**Ran:** `06_mlp_evidence_pack.py`. The test set is not used.

**Saw:**
- Root cause confirmed in scikit-learn 1.9.0 source (`_multilayer_perceptron.py` lines 646–656, 692, 799–819):
  10 internal validation rows, batch = 90, one step per epoch, accuracy steps of 0.1, rollback to the best epoch.
- Under A: 17.7 epochs (= gradient steps). The weights kept come from epoch 6.7 on average. The validation signal takes about 3 distinct values per run.
- B beats A in 30/30 paired runs. MLP-B's train–val gap is 0.209 vs XGBoost's 0.214.
- Model-choice spread: 0.175 with MLP-A, 0.053 with MLP-B, 0.052 without any MLP.

**Prepared:** `docs/SUPERVISOR_TALKING_POINTS.md`, with a spoken version, Q&A and an email draft.

---

## 2026-12-12 (later): Dissertation draft started in the university format

**Received:** MSc Dissertation Template, Cover Page and Style Sheet (copied to `docs/templates/`).

**Built:** `dissertation/` contains Markdown chapters 00–08, `build_docx.js` (applies the LMU style sheet) and `WORKFLOW.md`.
First build: about 6,100 words of draft. Schema validation passed.

**Written:** Ch. 1 (complete), Ch. 2 (from the proposal, with gaps marked), Ch. 3 (complete apart from the pending degradation details and the MLP decision), Ch. 4 (pilot implementation), Ch. 5 (pilot results and MLP diagnosis; RQ1–RQ3 degradation sections still pending), Ch. 6 (skeleton), references (corrected citations), appendices (outline).

**Note:** the old `Document/dissertation_draft.md` reported results produced with the broken MLP setting. It is superseded and should not be reused for results.

---

## 2026-12-12 (later): P4, degradation pipeline built and verified

**Wrote first:** `docs/P4_DEGRADATION_PROTOCOL.md`.
**Built:** `lab/degradation.py` (label noise, class imbalance at fixed n, feature corruption) and the defect settings in `config.py`.
**Checked:** `tests/check_degradation.py` passed **114/114**. The pipeline checks still pass 58/58.
**Audited:** `scripts/07_audit_degradation.py` (6 datasets × 5 seeds, n = 100).

**Saw:**
- Label noise is exact at every level. Imbalance class counts are exact (2:1 comes out as 67/33 because of rounding).
- Numeric corruption changes fewer cells on zero-heavy datasets: at 30%, Spambase 20.6%, Adult 24.9%, others about 29–30%. Cause: clipping to the training range (D-14).
- Categorical corruption is flat at 20% for the 30% level, because of the proposal's cap (D-13).
- 30% label noise moves the mean positive rate from 0.442 to 0.481. Symmetric flips push the class ratio towards 50/50. Keep this in mind when interpreting results.
- Pima cannot support most imbalance levels at n = 500 (D-16).

**Next:** P5, the degradation pilot at n = 100. This needs the MLP decision (D-10) first, or the pilot can run with both MLP settings.

---

## 2026-12-12 (later): Supervisory review, decisions, clean pilot re-run, P5 degradation pilot

**Review:** `08_supervisory_crosscheck.py` passed all checks:
- X1: results reproduce exactly.
- X2: hand-computed F1 and MCC match in 150/150 runs.
- X3: no leakage.
- X4: the Friedman statistic matches the formula.
- X5: option B is at least as good as A at n = 100 (30/30 runs), 250 (30/30) and 500 (20/30).

Decisions are recorded in D-17. They need ratification by the academic supervisor.

**Applied:** MLP option B (plus `mlp_es` as a robustness classifier), categorical corruption up to 30%, Pima excluded at n = 500.
Checks: pipeline 59/59, degradation 114/114.

**Clean pilot re-run (MLP B):** MLP 0.779 (was 0.615). Model-choice spread 0.054 (was 0.179). Friedman p = 0.036, W = 0.43.
The overfitting gap now rises with complexity (ρ = 0.90).

**P5 (n = 100, 1,800 runs, 80 s), analysis fixed in advance:**
- **RQ1:** H1 is supported for label noise (η² severity 0.48 vs classifier 0.15; 6/6 datasets; drop 0.127 vs spread 0.054) and for class imbalance (0.36 vs 0.20; 5/6 datasets). It is **not** supported for feature corruption (0.14 vs 0.29).
- **RQ2:** H2 is not supported for any defect. RF is the most robust to label noise (slope −0.26 vs −0.43 to −0.54 for the others). For imbalance, RF degrades the most.
- **RQ3:** label noise (0.127) > imbalance (0.063) > feature corruption (0.036) at maximum severity. Friedman p = 0.030. The ranking is consistent across model families (W = 0.84).
- **Robustness:** with the original MLP (`mlp_es`), H1 is **not** supported for any defect. The RQ1 conclusion depends on configuring the most complex model correctly. This is a key finding to discuss.

**Next:** P6, the full grid at n = 250 and 500 (confirmatory).

---

## 2026-12-12 (evening): P6, full grid and confirmatory analysis

The P6 addendum was fixed before running: common severity levels, and a robustness definition for verdicts.
Runs: n = 250 (1,980 runs, 108 s) and n = 500 (1,800 runs, 115 s, Pima excluded). No missing values.
Scripts: `10_analyze_degradation.py` for each n, then `11_analyze_across_n.py` → `outputs/full_grid/REPORT.md`.

- **H1 label noise:** supported at every n. **Robust.** η² severity 0.48–0.53 vs classifier 0.15–0.23; the drop is about 2× the model-choice spread.
- **H1 feature corruption:** rejected at every n. Robust.
- **H1 imbalance:** supported at 100 and 250, **rejected at 500**. The classifier share grows from 0.20 to 0.36 with n. The without-Pima check confirms this is a real n effect.
- **H2:** rejected for feature corruption and imbalance at every n. For label noise it is **formally supported at n = 250 and 500** (ρ = −0.70, exactly at the threshold). The MLP slope steepens with n while the others flatten, and RF is the most robust model at every n. Report it as narrow support.
- **RQ3:** LN > CI > FC at every n. Robust. Concordance across classifiers falls from 0.84 to 0.64 because RF ranks imbalance first.
- **Extended imbalance:** 8:1 costs 0.110, as much as 30% label noise.
- **Robustness with `mlp_es`:** H1 is rejected everywhere except label noise at n = 500, where early stopping has 50 validation rows.

Chapters updated: §5.9 confirmatory analysis, §5.10 discussion, Chapter 6 written in full, abstract rewritten (292 words).
**Still open:** supervisor ratification of D-17; the grid-search robustness check was never run (listed in the limitations); Acknowledgements; repository URL; the unverified references.

---

## 2026-12-12 (night): P8 robustness

Plan fixed before running: `docs/P8_ROBUSTNESS_PROTOCOL.md`.

**Part A, grid search** (`12_robustness_grid.py`; 2,970 fits; MAGIC Gamma):
- XGB: max_depth {2, 3, 5} × λ {0.1, 1, 10}. MLP: α {0.001, 0.01, 0.1} × max_iter {100, 200, 400}.
- The centre settings reproduce the main runs exactly (difference 0.0).
- 37/42 checks meet the ≥ 7/9 rule. The 5 failures all involve feature corruption on near-ties: the FC vs CI penalties differ by about 0.005 at n = 100, and the FC η² margin is within ±0.04 at n = 250 and 500.
- Label noise: severity η² ≥ 0.46 vs classifier ≤ 0.24 in every setting.
- Tuning on validation rows gains at most 0.003 F1 over Table 4, so the fixed settings are near-optimal.
- The MLP α effect is tiny (sklearn scales the L2 penalty by 1/n; checked that it is applied, max difference 0.012). The epoch budget matters more.

**Part B, 20 seeds at n = 100** (7,200 fits, 322 s):
- Seeds 0–4 are reproduced exactly.
- Every H1, H2 and RQ3 verdict is identical to the 5-seed result.

Write-up: §5.10 added, discussion moved to §5.11, Ch3 §3.12 and the Ch6 limitations, objectives and future work updated.

---

## 2026-12-12 (late): Writing gaps filled

- **References:** 25 of 26 DOIs checked against Crossref/DataCite (a web-fetch agent sent only DOIs). Corrections: Eberlein is 2025 (30(1), 16); Colavito is confirmed in J. Systems and Software 210, 111838; Brigato pages 2490–2497. 17 new verified sources were added. `references.bib` was synced (36 entries = 36 references), and every reference is cited in the text.
- **Literature review:** grew from 1,465 to 2,300 words (bias–variance theory, class vs attribute noise, the data-centric literature, tabular deep learning, imbalance × sample size, ensemble robustness to noise). The discussion now ties the RF result to Dietterich (2000), the ranking to Zhu and Wu (2004), and the imbalance trend to Japkowicz and Stephen (2002).
- **Figures** (`13_dissertation_figures.py`): the methodology flowchart was redrawn because the proposal SVG was outdated (it said epsilon-squared, 0–30% for every defect, and had no robustness step). The Gantt chart compares the plan with actual work; actual dates come only from the notebook (12 Dec 2026).
- **Appendix D:** three code excerpts added. `build_docx.js` gained support for fenced code blocks.
- **Still open, the student's to supply:** Majeed/Bhatt authors, Pima source, Grinsztajn and CleanML details, Ng accessed date, Gantt dates, ethics form, Acknowledgements, signature, AI declaration, repository URL.

## 2026-12-12 — Literature review extended to target
- Added §2.2.4 "Learning and evaluating with small samples" (Raudys & Jain 1991; Perlich, Provost & Simonoff 2003; Figueroa et al. 2012; Varoquaux 2018).
- Added §2.3.5 "Evaluating and comparing classifiers" (Sokolova & Lapalme 2009; Dietterich 1998; Demšar 2006; Lakens 2013; Olejnik & Algina 2003).
- Rewrote the statistical-practice paragraph in §2.4; added a Perlich row to Table 2.1; updated §2.1 and §2.7.
- 8 new references, all verified (Crossref; Perlich via the JMLR page since its DOI is deleted). References: 44. Chapter 2 is now ~3,100 words (target 3,000–3,500). Docx rebuilt and validated (~16,200 words).

## 2026-12-12 — Version control (P0)
- `git init` at `low-resource-tradeoff/` (the root that holds `data/raw`), branch `main`; first commit b644100 (300 files, ~25 MB). Ignored: `.venv/`, `node_modules/`, caches, `.DS_Store`.
- `thesis_lab/requirements-lock.txt` = `pip freeze` of the environment used for all runs (Python 3.14.3; sklearn 1.9.0, xgboost 3.4.0, numpy 2.5.2, pandas 3.0.5, scipy 1.18.0).
- No remote yet. Before making the repo public: decide whether the dissertation draft and the proposal PDF should be public before submission (similarity checking).
