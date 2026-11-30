"""Row-wise feature engineering. Nothing is learned from the data, so these are leakage-free."""

import numpy as np
import pandas as pd


def add_weather_features(X: pd.DataFrame) -> pd.DataFrame:
    """Daily changes, mean wind speed and cyclical month / day-of-year; drops `Date`."""
    X = X.copy()
    X["TempChange"] = X["Temp3pm"] - X["Temp9am"]
    X["HumidityDiff"] = X["Humidity9am"] - X["Humidity3pm"]
    X["PressureDiff"] = X["Pressure9am"] - X["Pressure3pm"]
    X["WindSpeedMean"] = (X["WindSpeed9am"] + X["WindSpeed3pm"]) / 2
    month, doy = X["Date"].dt.month, X["Date"].dt.dayofyear
    X["month_sin"], X["month_cos"] = np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)
    X["doy_sin"], X["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    return X.drop(columns="Date")


def add_housing_ratios(X: pd.DataFrame) -> pd.DataFrame:
    """Per-household ratios for the housing data."""
    X = X.copy()
    X["rooms_per_household"] = X["total_rooms"] / X["households"]
    X["bedrooms_per_room"] = X["total_bedrooms"] / X["total_rooms"]
    X["population_per_household"] = X["population"] / X["households"]
    return X
