"""
models.py -- the five classifiers (complexity axis) wrapped in a leakage-safe
preprocessing pipeline.

Preprocessing is fitted on the n training rows ONLY (inside the Pipeline):
  numeric      -> median imputation -> StandardScaler
  categorical  -> most-frequent imputation -> OneHotEncoder(handle_unknown="ignore")
"""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import CLASSIFIER_PARAMS, COMPLEXITY_ORDER, ROBUSTNESS_CLASSIFIERS

_CLASSES = {
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "xgboost": XGBClassifier,
    "mlp": MLPClassifier,
    "mlp_es": MLPClassifier,      # robustness variant (proposal option A)
}


def make_classifier(name, seed):
    params = dict(CLASSIFIER_PARAMS[name])
    if name != "logistic_regression":      # LR (lbfgs) is deterministic
        params["random_state"] = seed
    return _CLASSES[name](**params)


def make_pipeline(name, num_cols, cat_cols, seed):
    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())]), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols))
    pre = ColumnTransformer(transformers, sparse_threshold=0.0)
    return Pipeline([("pre", pre), ("clf", make_classifier(name, seed))])


ALL_CLASSIFIERS = list(COMPLEXITY_ORDER)          # the complexity axis (main analyses)
ROBUSTNESS = list(ROBUSTNESS_CLASSIFIERS)          # extra runs, reported separately
