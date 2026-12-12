"""
config.py -- the SINGLE source of truth for every fixed experimental setting.

Rule: no number that affects results may be hard-coded anywhere else.
If you change something here, log it in docs/DECISION_LOG.md.

Proposal cross-references are given as (Proposal §x.y / Table n).
"""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
LAB_DIR = Path(__file__).resolve().parent.parent           # thesis_lab/
PROJECT_DIR = LAB_DIR.parent                               # low-resource-tradeoff/
RAW_DIR = PROJECT_DIR / "data" / "raw"                     # read-only raw data
OUTPUT_DIR = LAB_DIR / "outputs"

# ── Datasets (Proposal §7.1 / Table 1) ─────────────────────────────────────────
DATASETS = [
    "spambase",
    "wine_quality_red",
    "pima_diabetes",
    "mushroom",
    "adult",
    "magic_gamma",
]

# Wine Quality (Red) is binarised as quality >= threshold -> 1 ("good").
# >= 6 gives a ~53/47 split; >= 7 would leave only ~14 positives in n=100,
# below the proposal's ~20-instance minority floor (§7.3). See DECISION_LOG D-03.
WINE_POSITIVE_THRESHOLD = 6

# ── Splitting (Proposal §7.1) ──────────────────────────────────────────────────
TEST_FRACTION = 0.30          # fixed, clean, held-out test set
TEST_SPLIT_SEED = 42          # NEVER changes: the test set is identical forever

# ── Pilot design ───────────────────────────────────────────────────────────────
PILOT_NAME = "pilot_n100_clean"
PILOT_N = 100                 # training subset size (smallest bracket)
SEEDS = [0, 1, 2, 3, 4]       # Proposal §7: five seeds per configuration

# ── Classifiers: fixed regularisation (Proposal §7.4 / Table 4) ────────────────
# Ordered from lowest to highest complexity (Proposal §7.2 / Table 2).
COMPLEXITY_ORDER = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost",
    "mlp",
]
COMPLEXITY_RANK = {name: i + 1 for i, name in enumerate(COMPLEXITY_ORDER)}

# MLP exactly as specified in the proposal (Table 4) = "option A".
# Kept as a named constant for the robustness analysis (D-10/D-11).
MLP_VARIANT_A = dict(hidden_layer_sizes=(64, 32), activation="relu", alpha=0.01,
                     early_stopping=True, n_iter_no_change=10, max_iter=200,
                     validation_fraction=0.1)

CLASSIFIER_PARAMS = {
    # l1_ratio=0 == pure L2 penalty (sklearn>=1.8 replaced penalty="l2").
    "logistic_regression": dict(C=1.0, l1_ratio=0.0, max_iter=1000),
    "decision_tree": dict(max_depth=4, min_samples_leaf=5),
    "random_forest": dict(n_estimators=100, max_depth=6, min_samples_leaf=3, n_jobs=1),
    "xgboost": dict(max_depth=3, n_estimators=100, learning_rate=0.1,
                    subsample=0.8, reg_lambda=1.0, n_jobs=1,
                    eval_metric="logloss", tree_method="hist"),
    # Option B (D-10/D-11, decided 2026-12-12): proposal settings with early
    # stopping OFF. At n=100 sklearn's early stopping used 10 validation rows and
    # stopped after ~18 gradient steps (evidence: outputs/evidence_mlp_option_b/).
    # alpha is the L2 penalty; max_iter caps epochs at 200.
    "mlp": {**MLP_VARIANT_A, "early_stopping": False},
    # Robustness only: the proposal's original MLP (option A). Not part of the
    # complexity axis; excluded from the main RQ analyses.
    "mlp_es": dict(MLP_VARIANT_A),
}
ROBUSTNESS_CLASSIFIERS = ["mlp_es"]

# ── Degradation (Proposal §7.3 / Table 3; see docs/P4_DEGRADATION_PROTOCOL.md) ─
SAMPLE_SIZES = [100, 250, 500]
DEFECT_TYPES = ["label_noise", "class_imbalance", "feature_corruption"]
LABEL_NOISE_RATES = [0.0, 0.1, 0.2, 0.3]
# majority:minority ratios per training size; 1 = balanced (Table 3)
IMBALANCE_RATIOS = {100: [1, 2, 4], 250: [1, 2, 4, 6], 500: [1, 2, 4, 6, 8]}
MIN_MINORITY = 20                       # floor on minority instances (§7.3)
# D-16 option (a): Pima pool (537 rows) is too small for n = 500
EXCLUDE_AT_N = {500: ["pima_diabetes"]}
FEATURE_CORRUPTION_RATES = [0.0, 0.1, 0.2, 0.3]
CATEGORICAL_CORRUPTION_MAX = 0.3        # D-13 option (b): raised from the proposal's 0.2 so all datasets share one scale
# distinct salts so different defects never share a random stream
DEFECT_SALT = {"label_noise": 101, "class_imbalance": 202, "feature_corruption": 303}

# ── Metrics (Proposal §7.5) ────────────────────────────────────────────────────
PRIMARY_METRIC = "macro_f1"
METRICS = ["macro_f1", "mcc", "balanced_accuracy", "auc_roc"]

# ── Statistics ─────────────────────────────────────────────────────────────────
ALPHA = 0.05
