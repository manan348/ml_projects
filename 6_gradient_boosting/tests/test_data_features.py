import pandas as pd

from src import config, data
from src.features import cardio_features, diabetes_ordinal


def test_cardio_cleaning_removes_impossible_records():
    X, y, rep = data.load_cardio()
    assert rep["rows_clean"] == len(X) == len(y)
    assert X["ap_hi"].between(70, 250).all() and X["ap_lo"].between(40, 200).all()
    assert (X["ap_hi"] >= X["ap_lo"]).all()
    assert rep["rows_clean"] > 0.95 * rep["rows_raw"]


def test_cardio_features():
    X = pd.DataFrame({"age": [365.25 * 50], "gender": [1], "height": [200], "weight": [80.0], "ap_hi": [120],
                      "ap_lo": [80], "cholesterol": [1], "gluc": [1], "smoke": [0], "alco": [0], "active": [1]})
    out = cardio_features(X)
    assert list(out.columns) == config.CARDIO_FEATURES
    assert out.loc[0, "age_years"] == 50 and out.loc[0, "bmi"] == 20 and out.loc[0, "pulse_pressure"] == 40


def test_diabetes_excludes_later_diagnoses_and_ranks_ordinals():
    X, y = data.load_diabetes()
    assert not set(config.DIABETES_OUTCOMES) & set(X.columns)
    assert y.name == config.DIABETES_TARGET
    ranked = diabetes_ordinal(X.head(200))
    assert ranked["income_level"].between(0, 4).all() and ranked["education_level"].between(0, 3).all()
