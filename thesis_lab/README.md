# thesis_lab: clean rebuild of the experiment

This is a fresh, self-contained rebuild of the dissertation experiment.
Raw data is read from `../data/raw/` and never modified. The older `../src/` code is untouched.

## Start here

1. `docs/ROADMAP.md`: the whole thesis, phase by phase
2. `docs/PILOT_PROTOCOL.md`: what the current experiment is and why
3. `outputs/pilot_n100_clean/REPORT.md`: the results
4. `docs/DECISION_LOG.md`: every choice made, and the evidence for it
5. `references/REFERENCE_LOG.md`: reference verification status and what to fix
6. The dissertation text is not part of this public repository.

## Environment

The repository root is `low-resource-tradeoff/` (git, branch `main`). To recreate the exact environment used for every run (Python 3.14.3):

```bash
python3.14 -m venv .venv && .venv/bin/pip install -r thesis_lab/requirements-lock.txt
```

## Reproduce everything (about 30 seconds)

```bash
cd low-resource-tradeoff
.venv/bin/python thesis_lab/scripts/01_audit_data.py      # dataset table
.venv/bin/python thesis_lab/tests/check_pipeline.py       # 59 control checks
.venv/bin/python thesis_lab/scripts/02_run_pilot.py       # 150 runs
.venv/bin/python thesis_lab/scripts/03_analyze_pilot.py   # stats + figures + REPORT.md
.venv/bin/python thesis_lab/scripts/04_diagnose_mlp.py    # MLP underfitting evidence (test-based, historical)
.venv/bin/python thesis_lab/scripts/05_diagnose_mlp_validation.py  # same check, test set never used
.venv/bin/python thesis_lab/scripts/06_mlp_evidence_pack.py  # full evidence for MLP option B -> outputs/evidence_mlp_option_b/EVIDENCE.md
.venv/bin/python thesis_lab/tests/check_degradation.py      # 114 degradation checks
.venv/bin/python thesis_lab/scripts/07_audit_degradation.py  # intended vs realised severity
.venv/bin/python thesis_lab/scripts/08_supervisory_crosscheck.py  # independent cross-check (X1–X5)
.venv/bin/python thesis_lab/scripts/09_run_degradation.py       # P5 degradation pilot, n = 100 (1,800 runs)
.venv/bin/python thesis_lab/scripts/10_analyze_degradation.py   # pre-registered analysis for one n (default 100) -> REPORT.md
.venv/bin/python thesis_lab/scripts/09_run_degradation.py 250 500  # P6 full grid
.venv/bin/python thesis_lab/scripts/10_analyze_degradation.py 250 && .venv/bin/python thesis_lab/scripts/10_analyze_degradation.py 500
.venv/bin/python thesis_lab/scripts/11_analyze_across_n.py     # confirmatory cross-n analysis -> outputs/full_grid/REPORT.md
.venv/bin/python thesis_lab/scripts/12_robustness_grid.py      # P8 part A: constrained grid search
.venv/bin/python thesis_lab/scripts/13_dissertation_figures.py  # methodology flowchart + Gantt chart
.venv/bin/python thesis_lab/scripts/09_run_degradation.py 100 --seeds 20 && .venv/bin/python thesis_lab/scripts/10_analyze_degradation.py 100 _seeds20  # P8 part B
```

## Layout

```
lab/          config.py (ALL fixed settings) · data.py · splits.py · degradation.py · models.py · metrics.py · provenance.py
scripts/      numbered steps, run in order
tests/        check_pipeline.py: proves the controls (frozen test set, no leakage, determinism, Table 4)
outputs/      generated only by scripts, never edited by hand
docs/         roadmap, protocol, decision log, lab notebook
references/   references.bib (import into Zotero) and the verification log
```

## The proof chain

The proof for an examiner runs in this order:
`manifest.json` (code, data hashes and package versions) → `train_indices.json` (exact rows used) →
`runs.csv` (every raw result) → `analysis/*.csv` → `REPORT.md` (numbers inserted by code).
