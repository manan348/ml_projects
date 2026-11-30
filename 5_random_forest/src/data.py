"""Loading and splitting the two datasets."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


# ---- weatherAUS ---------------------------------------------------------------------------
def load_weather(path=config.WEATHER_CSV) -> pd.DataFrame:
    """Raw weatherAUS data with `Date` parsed (rows with a missing label included)."""
    return pd.read_csv(path, parse_dates=["Date"])


def load_weather_labelled(path=config.WEATHER_CSV):
    """Labelled rows sorted by date, as (X, y, n_dropped).

    Rows without `RainTomorrow` are dropped: imputing the target would invent labels.
    """
    df = load_weather(path)
    n_all = len(df)
    df = df.dropna(subset=[config.WEATHER_TARGET]).sort_values(["Date", "Location"]).reset_index(drop=True)
    y = df[config.WEATHER_TARGET].eq("Yes").astype(int)
    X = df.drop(columns=config.WEATHER_TARGET)
    return X, y, n_all - len(df)


def time_split(X: pd.DataFrame, y: pd.Series, test_fraction=config.TEST_FRACTION):
    """Train on the past, test on the most recent `test_fraction` of rows (cut on a whole day).

    A random split would leak: neighbouring days and stations share the same weather systems.
    """
    cutoff = X["Date"].quantile(1 - test_fraction).normalize()
    is_test = X["Date"] >= cutoff
    X_tr, y_tr = X[~is_test].reset_index(drop=True), y[~is_test].reset_index(drop=True)
    X_te, y_te = X[is_test].reset_index(drop=True), y[is_test].reset_index(drop=True)
    return X_tr, X_te, y_tr, y_te, cutoff


def describe_split(X_tr, X_te, y_tr, y_te, cutoff) -> dict:
    def part(X, y):
        return {"rows": len(X), "from": str(X["Date"].min().date()), "to": str(X["Date"].max().date()),
                "rain_rate": float(y.mean()), "stations": int(X["Location"].nunique())}
    return {"cutoff_date": str(cutoff.date()), "train": part(X_tr, y_tr), "test": part(X_te, y_te)}


def climate_groups(X_tr: pd.DataFrame, y_tr: pd.Series) -> pd.Series:
    """Station -> dry / moderate / wet, from TRAINING rain rates only (used for the bias check)."""
    station_rate = y_tr.groupby(X_tr["Location"]).mean()
    return pd.qcut(station_rate, 3, labels=["dry", "moderate", "wet"]).astype(str)


# ---- California housing --------------------------------------------------------------------
def load_housing(path=config.HOUSING_CSV):
    df = pd.read_csv(path)
    return df.drop(columns=[config.HOUSING_TARGET]), df[config.HOUSING_TARGET]


def housing_split(X: pd.DataFrame, y: pd.Series, test_size=0.2):
    """80/20 split stratified on income bands, identical to ../4_decision_tree."""
    income_band = pd.cut(X["median_income"], [0, 1.5, 3, 4.5, 6, np.inf], labels=False)
    return train_test_split(X, y, test_size=test_size, random_state=config.SEED, stratify=income_band)
