"""
data.py -- load the six benchmark datasets from data/raw/ (read-only, offline).

Every loader returns (X, y, info):
  X    : DataFrame of features (original column types kept)
  y    : Series of 0/1 integers
  info : dict with the raw file(s) used, so provenance can be hashed.
"""
import pandas as pd

from .config import RAW_DIR, WINE_POSITIVE_THRESHOLD

_ADULT_COLS = ["age", "workclass", "fnlwgt", "education", "education_num",
               "marital_status", "occupation", "relationship", "race", "sex",
               "capital_gain", "capital_loss", "hours_per_week",
               "native_country", "income"]
_MAGIC_COLS = ["fLength", "fWidth", "fSize", "fConc", "fConc1", "fAsym",
               "fM3Long", "fM3Trans", "fAlpha", "fDist", "class"]


def _spambase():
    f = RAW_DIR / "spambase.csv"
    df = pd.read_csv(f)
    return df.drop(columns="spam"), df["spam"].astype(int), [f]


def _wine_quality_red():
    # Built from the ORIGINAL combined file so the binarisation rule is
    # visible in code (not hidden in a pre-processed csv).
    f = RAW_DIR / "wine_quality.csv"
    df = pd.read_csv(f)
    df = df[df["type"] == "red"].drop(columns="type").reset_index(drop=True)
    y = (df["quality"] >= WINE_POSITIVE_THRESHOLD).astype(int)
    return df.drop(columns="quality"), y, [f]


def _pima_diabetes():
    # NOTE: zeros in Glucose/BloodPressure/SkinThickness/Insulin/BMI are
    # physiologically impossible (organic missingness). Kept as-is on purpose:
    # the "clean" condition means "as published", see DECISION_LOG D-04.
    f = RAW_DIR / "diabetes.csv"
    df = pd.read_csv(f)
    return df.drop(columns="Outcome"), df["Outcome"].astype(int), [f]


def _mushroom():
    f = RAW_DIR / "mushroom.csv"
    df = pd.read_csv(f)
    y = df["Class"].str.strip().map({"edible": 0, "poisonous": 1}).astype(int)
    X = df.drop(columns="Class").astype(str)   # every feature is categorical
    return X, y, [f]


def _adult():
    f1, f2 = RAW_DIR / "adult" / "adult.data", RAW_DIR / "adult" / "adult.test"
    kw = dict(header=None, names=_ADULT_COLS, skipinitialspace=True, na_values="?")
    a = pd.read_csv(f1, **kw)
    b = pd.read_csv(f2, skiprows=1, **kw)
    b["income"] = b["income"].str.rstrip(".")
    df = pd.concat([a, b], ignore_index=True).dropna().reset_index(drop=True)
    y = df["income"].map({"<=50K": 0, ">50K": 1}).astype(int)
    return df.drop(columns="income"), y, [f1, f2]


def _magic_gamma():
    f = RAW_DIR / "magic_gamma" / "magic04.data"
    df = pd.read_csv(f, header=None, names=_MAGIC_COLS)
    y = df["class"].map({"g": 1, "h": 0}).astype(int)
    return df.drop(columns="class"), y, [f]


LOADERS = {
    "spambase": _spambase,
    "wine_quality_red": _wine_quality_red,
    "pima_diabetes": _pima_diabetes,
    "mushroom": _mushroom,
    "adult": _adult,
    "magic_gamma": _magic_gamma,
}


def load(name):
    X, y, files = LOADERS[name]()
    assert len(X) == len(y) and y.isin([0, 1]).all(), name
    return X.reset_index(drop=True), y.reset_index(drop=True), {"files": files}


def feature_types(X):
    """Split columns into numeric and categorical lists."""
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return num, cat
