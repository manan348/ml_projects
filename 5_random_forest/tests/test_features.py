import numpy as np
import pandas as pd

from src.features import add_housing_ratios, add_weather_features


def test_weather_features_are_row_wise_and_drop_date():
    X = pd.DataFrame({"Date": pd.to_datetime(["2015-01-15", "2015-07-15"]),
                      "Temp9am": [10.0, 5.0], "Temp3pm": [20.0, 8.0],
                      "Humidity9am": [80.0, 90.0], "Humidity3pm": [50.0, 85.0],
                      "Pressure9am": [1015.0, 1010.0], "Pressure3pm": [1012.0, 1011.0],
                      "WindSpeed9am": [10.0, 20.0], "WindSpeed3pm": [20.0, 30.0]})
    out = add_weather_features(X)
    assert "Date" not in out
    assert out["TempChange"].tolist() == [10.0, 3.0]
    assert out["WindSpeedMean"].tolist() == [15.0, 25.0]
    # cyclical month: January and July sit on opposite sides of the circle
    assert np.sign(out["month_cos"].iloc[0]) != np.sign(out["month_cos"].iloc[1])
    # the input frame is not modified
    assert "TempChange" not in X


def test_housing_ratios():
    X = pd.DataFrame({"total_rooms": [10.0], "total_bedrooms": [2.0], "population": [6.0], "households": [2.0]})
    out = add_housing_ratios(X)
    assert out.loc[0, "rooms_per_household"] == 5.0
    assert out.loc[0, "bedrooms_per_room"] == 0.2
    assert out.loc[0, "population_per_household"] == 3.0
