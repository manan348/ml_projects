"""Row-wise feature engineering for the tabular projects (leakage-free: nothing is learned)."""

import pandas as pd

from . import config


def cardio_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["age_years"] = X["age"] / 365.25
    X["bmi"] = X["weight"] / (X["height"] / 100) ** 2
    X["pulse_pressure"] = X["ap_hi"] - X["ap_lo"]
    return X[config.CARDIO_FEATURES]


def diabetes_ordinal(X: pd.DataFrame) -> pd.DataFrame:
    """Map ordered categories to their rank (a fixed mapping, not fitted)."""
    X = X.copy()
    for col, order in config.DIABETES_ORDINAL.items():
        X[col] = X[col].map({v: i for i, v in enumerate(order)})
    return X
