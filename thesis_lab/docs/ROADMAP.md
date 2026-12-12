# Thesis roadmap: from blank page to submission

*Quantifying the Relative Impact of Data Quality and Model Complexity on Low-Resource Classification Performance*

## 0. The thesis in one paragraph (memorise this)

When you have only 100–500 labelled rows, is it better to spend effort **cleaning the data** or **choosing a different model**?
You answer this by deliberately damaging clean public datasets in controlled amounts (label noise, class imbalance, feature corruption) and training five models of increasing complexity on each damaged copy.
You then measure which factor moves macro-F1 more (RQ1), whether complex models suffer more from damage (RQ2), and which damage type hurts most (RQ3).

## 1. The logic of the experiment

```
 dataset ──► frozen clean TEST set (30%) ─────────────────────────────┐
    │                                                                 │
    └─► 70% POOL ─► draw n rows (seed) ─► inject ONE defect ─► train ─► score
                    n ∈ {100,250,500}     type × severity      5 models   macro-F1, MCC…
```

| Factor | Role | Levels |
|---|---|---|
| Dataset | block (repeated measure) | 6 |
| n | condition | 100, 250, 500 |
| Defect type × severity | **data-quality factor** | label noise 0/10/20/30%, imbalance (by n), feature corruption 0/10/20/30% |
| Classifier | **complexity factor** | LR < DT < RF < XGB < MLP |
| Seed | replication | 0–4 |

How each research question is answered:

- **RQ1:** Compare effect sizes. How much does F1 change across defect severity (holding the model fixed), versus across models (holding the data fixed)?
- **RQ2:** The ΔF1 (clean − degraded) slope against severity, by classifier. Do complex models have steeper slopes?
- **RQ3:** Rank the defects by mean ΔF1 at matched severity. Is the ranking the same within each model family?

## 2. Phases: what to build, and the proof each phase must leave behind

| Phase | Build | Proof you must keep (→ appendix) | Status |
|---|---|---|---|
| **P0 Setup** | Git repo, venv, `requirements-lock.txt`, folder layout | First commit, `pip freeze` | ✅ git initialised 2026-12-12 (commit b644100, branch main); `requirements-lock.txt` frozen; no remote yet |
| **P1 Data** | Loaders and audit table | `outputs/data_audit.csv`, SHA-256 hashes | ✅ |
| **P2 Controls** | Split and sampling, plus the checks that prove them | `outputs/pipeline_checks.txt` | ✅ 59/59 |
| **P3 Clean pilot** | n = 100, no defects | `outputs/pilot_n100_clean/` (runs, indices, manifest, REPORT) | ✅ re-run with MLP option B (D-17); old run archived |
| **P4 Degradation** | `lab/degradation.py`: one function per defect, each with its own check (e.g. "exactly 20% of labels flipped", "test set untouched", "minority ≥ 20") | A defect-check log, before/after plots | ✅ 114/114 checks; D-13, D-16 open |
| **P5 Pilot with defects** | n = 100, all defects, 1 dataset → then all datasets | Pilot report v2: first real RQ1–3 numbers | ✅ n = 100 done (1,800 runs) |
| **P6 Full grid** | n = 100/250/500, resumable runner | `runs.csv` (~5–10k rows), manifest | ✅ done 2026-12-12 |
| **P7 Analysis** | Friedman/Nemenyi/W per RQ, ΔF1 curves, heatmaps, CD diagrams; optional mixed model | `analysis/*.csv`, `figures/*.png` | 🟡 pre-registered RQ1–3 analysis done per n and across n (scripts 10–11); still optional: CD diagrams for degradation, mixed model |
| **P8 Robustness** | Small grid search on 2 models × 1 dataset (proposal §7.4); 20-seed stability check | Robustness appendix | ✅ done 2026-12-12 (grid 37/42; 20 seeds: all verdicts unchanged) |
| **P9 Writing** | Chapters (below) | Drafts plus supervisor feedback log | 🟡 full draft built (~16,200 words); student inputs, supervisor feedback and proofread outstanding |
| **P10 Release** | Tag the repo version, add README "how to reproduce", archive (e.g. Zenodo DOI) | Repo URL in the thesis | ⬜ |

Rule for every phase: **protocol → code → checks → run → auto-generated report → lab notebook entry → decision log.**

## 3. Dissertation chapter plan (typical London Met MSc structure; confirm with your module handbook)

| Ch. | Content | Built from | ~Words |
|---|---|---|---|
| 1 Introduction | Problem, RQs, hypotheses, contribution | Proposal §1–5 | 1,500 |
| 2 Literature review | Data-centric AI · data-quality benchmarks · small-data models · defect types · the gap | `references/` | 3,500 |
| 3 Methodology | Design, datasets, complexity definition, degradation, regularisation, metrics, statistics, reproducibility | `PILOT_PROTOCOL.md`, `DECISION_LOG.md`, `config.py` | 3,000 |
| 4 Implementation | Pipeline architecture, the control checks, provenance | `lab/`, `tests/` | 1,500 |
| 5 Results | Pilot → RQ1 → RQ2 → RQ3, with figures and tables. Only what the numbers show. | `REPORT.md` files | 3,000 |
| 6 Discussion | Answer each hypothesis, compare with the literature, practical guidance, limitations | Results + references | 2,500 |
| 7 Conclusion | Answers, contributions, future work | — | 800 |
| Appendices | Full tables, check logs, manifests, decision log, repo link, AI-use disclosure | `outputs/`, `docs/` | — |

## 4. Limitations to report honestly (start a list now)

- Defects are synthetic and injected one at a time. Real data usually has several at once.
- 6 datasets means low statistical power for dataset-level Friedman tests (N = 6).
- Regularisation is fixed per model, so results depend on those settings (hence P8).
- Pima has missing values coded as zeros (D-04). Mushroom is near the performance ceiling.
- MLP early stopping at small n (D-10).

## 5. Time plan (from today, 12 Dec 2026, against your proposal's January 2027 finalisation)

You are behind the proposal timeline: Phases 3–5 were planned for August to December.
Tell your supervisor this now and agree a realistic submission date. Phases P4–P7 need about 3–4 focused weeks.
The code runs in minutes, so writing is the bottleneck, not compute.
