# Quantifying the Relative Impact of Data Quality and Model Complexity on Low-Resource Classification Performance

Code, data and results for an MSc dissertation (CT7P01NI, London Metropolitan University / Islington College).

The experiment compares how much classification performance (macro F1) depends on **data quality** (label noise, feature corruption, class imbalance at graded severities) versus **model complexity** (logistic regression < decision tree < random forest < XGBoost < MLP) at small training sizes (n = 100, 250, 500) on six public tabular datasets.

Everything lives in [`thesis_lab/`](thesis_lab/README.md): start with its README.

```bash
python3.14 -m venv .venv && .venv/bin/pip install -r thesis_lab/requirements-lock.txt
.venv/bin/python thesis_lab/tests/check_pipeline.py      # 59 control checks
.venv/bin/python thesis_lab/tests/check_degradation.py   # 114 defect checks
```

- `data/raw/`: the six benchmark datasets as downloaded (read-only; never modified by the code).
- `thesis_lab/lab/`: all fixed settings and the pipeline; `scripts/`: numbered steps; `tests/`: control checks.
- `thesis_lab/outputs/`: every run (`runs.csv`), the exact training indices, manifests (code/data hashes, package versions) and reports.
- `thesis_lab/docs/`: protocols fixed before each phase, the decision log and the lab notebook.

The dissertation text itself is not included in this repository.
