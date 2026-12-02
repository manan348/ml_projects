"""Tuning, scoring and per-group (fairness) metrics.

SVMs output a margin, not a probability, so ranking metrics use `decision_function`;
decision metrics use the default margin threshold of 0.
"""

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from . import config


def scores(model, X) -> np.ndarray:
    return model.decision_function(X)


def binary_metrics(y, s, threshold=0.0) -> dict:
    pred = (np.asarray(s) >= threshold).astype(int)
    return {"pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s),
            "f1": f1_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred)}


def tune(pipe, grid, X, y, folds=3):
    """Grid search scored on PR-AUC (average precision), which suits an imbalanced target."""
    t = time.time()
    cv = StratifiedKFold(folds, shuffle=True, random_state=config.SEED)
    gs = GridSearchCV(pipe, grid, scoring="average_precision", cv=cv, n_jobs=-1).fit(X, y)
    print(f"    best {gs.best_params_}  CV PR-AUC {gs.best_score_:.3f}  ({time.time() - t:.0f}s)")
    return gs


def fit_and_score(name, pipe, X_tr, y_tr, X_te, y_te) -> tuple:
    """Refit on the full training set, score the test set once."""
    t = time.time()
    model = clone(pipe).fit(X_tr, y_tr)
    s = scores(model, X_te)
    m = binary_metrics(y_te, s)
    print(f"  {name:<22} test PR-AUC {m['pr_auc']:.3f} | ROC-AUC {m['roc_auc']:.3f} | "
          f"F1 {m['f1']:.3f} | recall {m['recall']:.3f}  (fit {time.time() - t:.0f}s)")
    return model, s, m


def metrics_by_group(y, s, groups: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(s), "g": np.asarray(groups)})
    rows = []
    for g, d in df.groupby("g", observed=True):
        if d["y"].nunique() < 2:
            continue
        m = binary_metrics(d["y"], d["s"])
        rows.append({groups.name: g, "rows": len(d), "positive_rate": d["y"].mean(),
                     "predicted_positive_rate": (d["s"] >= 0).mean(),
                     **{k: m[k] for k in ["roc_auc", "precision", "recall", "f1"]}})
    return pd.DataFrame(rows).set_index(groups.name)
