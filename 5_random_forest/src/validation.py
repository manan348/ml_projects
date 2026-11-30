"""Date-based cross-validation and out-of-fold predictions."""

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit, cross_validate

from .metrics import classification_metrics

SCORING = {"pr_auc": "average_precision", "roc_auc": "roc_auc", "f1": "f1",
           "precision": "precision", "recall": "recall"}


def date_folds(dates: pd.Series, n_splits=5, gap_days=7):
    """Expanding-window folds over *unique dates*.

    All stations of one day stay in the same fold, validation always comes after training,
    and `gap_days` separate the two. Returns a list of (train_idx, val_idx) arrays.
    """
    days = np.sort(dates.unique())
    folds = []
    for _, va_d in TimeSeriesSplit(n_splits=n_splits).split(days):
        cutoff = days[va_d[0]] - np.timedelta64(gap_days, "D")
        tr = np.flatnonzero(dates.values < cutoff)
        va = np.flatnonzero(dates.isin(days[va_d]).values)
        folds.append((tr, va))
    return folds


def oof_proba(model, X, y, folds) -> np.ndarray:
    """Validation-fold probabilities; NaN for rows never validated (the first training block)."""
    p = np.full(len(y), np.nan)
    for tr, va in folds:
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        p[va] = m.predict_proba(X.iloc[va])[:, 1]
    return p


def cv_model(model, name, X, y, folds) -> dict:
    """Cross-validate a fitted-per-fold model; mean / std of every score plus training PR-AUC."""
    t = time.time()
    r = cross_validate(model, X, y, cv=folds, scoring=SCORING, return_train_score=True, n_jobs=1)
    row = {"model": name}
    for k in SCORING:
        row[f"cv_{k}"] = r[f"test_{k}"].mean()
        row[f"cv_{k}_std"] = r[f"test_{k}"].std()
    row["train_pr_auc"] = r["train_pr_auc"].mean()
    print(f"  {name:<38} PR-AUC {row['cv_pr_auc']:.3f} ± {row['cv_pr_auc_std']:.3f} | "
          f"ROC-AUC {row['cv_roc_auc']:.3f} | F1@0.5 {row['cv_f1']:.3f} | train PR-AUC "
          f"{row['train_pr_auc']:.3f}  ({time.time() - t:.0f}s)")
    return row


def cv_rule(score_fn, name, X, y, folds) -> dict:
    """Score a fixed rule (no fitting) on the same validation folds as the models."""
    vals = {k: [] for k in SCORING}
    for _, va in folds:
        m = classification_metrics(y.iloc[va], score_fn(X.iloc[va]), 0.5)
        for k in vals:
            vals[k].append(m[k])
    row = {"model": name, **{f"cv_{k}": np.mean(v) for k, v in vals.items()},
           **{f"cv_{k}_std": np.std(v) for k, v in vals.items()}}
    print(f"  {name:<38} PR-AUC {row['cv_pr_auc']:.3f} | F1 {row['cv_f1']:.3f} | recall {row['cv_recall']:.3f}")
    return row
