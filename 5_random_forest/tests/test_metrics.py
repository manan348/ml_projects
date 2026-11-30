import numpy as np
import pandas as pd
import pytest

from src.metrics import best_f1_threshold, classification_metrics, metrics_by_group


def test_perfect_ranking():
    y = np.array([0, 0, 1, 1])
    m = classification_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]), 0.5)
    assert m["pr_auc"] == pytest.approx(1.0)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(1.0)


def test_always_no_baseline_scores_prevalence():
    y = np.array([0, 0, 0, 1])
    m = classification_metrics(y, np.zeros(4), 0.5)
    assert m["pr_auc"] == pytest.approx(0.25)
    assert m["recall"] == 0 and m["accuracy"] == pytest.approx(0.75)


def test_best_f1_threshold_separates_classes():
    y = np.array([0, 0, 0, 1, 1])
    thr = best_f1_threshold(y, np.array([0.1, 0.2, 0.3, 0.35, 0.9]))
    assert 0.3 < thr <= 0.35


def test_groups_with_one_class_are_skipped():
    y = pd.Series([0, 1, 0, 0])
    groups = pd.Series(["a", "a", "b", "b"], name="station")
    out = metrics_by_group(y, np.array([0.2, 0.8, 0.1, 0.3]), groups, 0.5)
    assert out.index.tolist() == ["a"]
    assert out.index.name == "station"
