"""Paths, random seed and column definitions shared by every module."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
SEED = 42

# ---- weatherAUS (classification) --------------------------------------------------------
WEATHER_CSV = DATA_DIR / "weatherAUS.csv"
WEATHER_TARGET = "RainTomorrow"
WEATHER_CAT = ["Location", "WindGustDir", "WindDir9am", "WindDir3pm", "RainToday"]
WEATHER_RAW_NUM = ["MinTemp", "MaxTemp", "Rainfall", "Evaporation", "Sunshine", "WindGustSpeed",
                   "WindSpeed9am", "WindSpeed3pm", "Humidity9am", "Humidity3pm", "Pressure9am",
                   "Pressure3pm", "Cloud9am", "Cloud3pm", "Temp9am", "Temp3pm"]
WEATHER_ENGINEERED = ["TempChange", "HumidityDiff", "PressureDiff", "WindSpeedMean",
                      "month_sin", "month_cos", "doy_sin", "doy_cos"]
WEATHER_NUM = WEATHER_RAW_NUM + WEATHER_ENGINEERED
# Missingness is structural for these (whole stations lack the instrument), so they get a flag.
WEATHER_FLAGGED = ["Sunshine", "Evaporation", "Cloud9am", "Cloud3pm", "Pressure9am", "Pressure3pm",
                   "WindGustSpeed"]
TEST_FRACTION = 0.2  # most recent 20 % of dates

# Plausible physical ranges; values outside are flagged in the EDA, never changed.
WEATHER_RANGES = {
    "MinTemp": (-15, 50), "MaxTemp": (-10, 55), "Temp9am": (-15, 50), "Temp3pm": (-10, 55),
    "Rainfall": (0, 500), "Evaporation": (0, 100), "Sunshine": (0, 15),
    "WindGustSpeed": (0, 200), "WindSpeed9am": (0, 150), "WindSpeed3pm": (0, 150),
    "Humidity9am": (0, 100), "Humidity3pm": (0, 100),
    "Pressure9am": (950, 1050), "Pressure3pm": (950, 1050),
    "Cloud9am": (0, 8), "Cloud3pm": (0, 8),  # oktas; 9 = sky obscured
}
SEASON = {12: "summer", 1: "summer", 2: "summer", 3: "autumn", 4: "autumn", 5: "autumn",
          6: "winter", 7: "winter", 8: "winter", 9: "spring", 10: "spring", 11: "spring"}

# ---- California housing (regression) ----------------------------------------------------
HOUSING_CSV = DATA_DIR / "housing.csv"
HOUSING_TARGET = "median_house_value"
HOUSING_CAT = ["ocean_proximity"]
HOUSING_RATIOS = ["rooms_per_household", "bedrooms_per_room", "population_per_household"]
# Test-set results of the tuned single tree in ../4_decision_tree, for comparison.
DECISION_TREE_TEST = {"test_r2": 0.751, "test_rmse": 57_008, "test_mae": 37_674}
