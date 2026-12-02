"""Tuning and metrics for the tabular projects."""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error, precision_score,
                             r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold

from . import config


def tune(make, space, X, y, scoring, classification=True, n_iter=8, folds=5):
    """Randomised search on the training set (or a plain CV score when there is nothing to tune).
    Returns (best_estimator_unfitted_params, best_cv_score, best_params)."""
    t = time.time()
    cv = (StratifiedKFold if classification else KFold)(folds, shuffle=True, random_state=config.SEED)
    model = make()
    if not space:
        from sklearn.model_selection import cross_val_score
        score = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1).mean()
        print(f"    CV {scoring} {score:.4f}  ({time.time() - t:.0f}s)")
        return model, score, {}
    rs = RandomizedSearchCV(model, space, n_iter=n_iter, scoring=scoring, cv=cv, random_state=config.SEED,
                            n_jobs=-1, refit=False).fit(X, y)
    print(f"    best {rs.best_params_}  CV {scoring} {rs.best_score_:.4f}  ({time.time() - t:.0f}s)")
    return model.set_params(**rs.best_params_), rs.best_score_, rs.best_params_


def classification_metrics(y, p, threshold=0.5) -> dict:
    pred = (np.asarray(p) >= threshold).astype(int)
    return {"roc_auc": roc_auc_score(y, p), "accuracy": accuracy_score(y, pred), "f1": f1_score(y, pred),
            "precision": precision_score(y, pred), "recall": recall_score(y, pred)}


def regression_metrics(y, pred) -> dict:
    return {"r2": r2_score(y, pred), "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "mae": mean_absolute_error(y, pred)}


def metrics_by_group(y, p, groups: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "g": np.asarray(groups)})
    rows = []
    for g, d in df.groupby("g", observed=True):
        m = classification_metrics(d["y"], d["p"])
        rows.append({groups.name: g, "rows": len(d), "positive_rate": d["y"].mean(), **m})
    return pd.DataFrame(rows).set_index(groups.name)
