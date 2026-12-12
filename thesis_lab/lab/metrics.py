"""metrics.py -- the four evaluation metrics (Proposal §7.5)."""
from sklearn.metrics import (balanced_accuracy_score, f1_score,
                             matthews_corrcoef, roc_auc_score)


def score(y_true, y_pred, y_prob):
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "auc_roc": roc_auc_score(y_true, y_prob),
    }
