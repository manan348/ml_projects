"""Evaluation metrics and threshold selection."""

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             mean_squared_error, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)


def classification_metrics(y, p, threshold) -> dict:
    """Ranking metrics on probabilities `p`, decision metrics at `threshold`."""
    pred = (np.asarray(p) >= threshold).astype(int)
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "f1": f1_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "accuracy": float((pred == np.asarray(y)).mean()), "brier": brier_score_loss(y, p),
            "threshold": threshold}


def best_f1_threshold(y, p) -> float:
    """Threshold that maximises F1. Call it on training (out-of-fold) predictions only."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.argmax(f1[:-1])])


def metrics_by_group(y, p, groups: pd.Series, threshold) -> pd.DataFrame:
    """Per-group test metrics (groups with a single class are skipped)."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "g": np.asarray(groups)})
    rows = []
    for g, d in df.groupby("g"):
        if d["y"].nunique() < 2:
            continue
        m = classification_metrics(d["y"], d["p"].values, threshold)
        rows.append({groups.name: g, "rows": len(d), "rain_rate": d["y"].mean(),
                     **{k: m[k] for k in ["pr_auc", "roc_auc", "f1", "precision", "recall"]}})
    return pd.DataFrame(rows).set_index(groups.name)


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))
