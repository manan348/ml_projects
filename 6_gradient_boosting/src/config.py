"""Paths, seed and column definitions."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
SEED = 42
TEST_SIZE = 0.2

# ---- cardiovascular disease (classification) ----------------------------------------------
CARDIO_CSV = DATA_DIR / "cardio_train.csv"
CARDIO_TARGET = "cardio"
# Physiologically plausible ranges; rows outside are data-entry errors (e.g. blood pressure 16020).
CARDIO_VALID = {"ap_hi": (70, 250), "ap_lo": (40, 200), "height": (120, 220), "weight": (30, 200)}
CARDIO_FEATURES = ["age_years", "gender", "height", "weight", "bmi", "ap_hi", "ap_lo", "pulse_pressure",
                   "cholesterol", "gluc", "smoke", "alco", "active"]

# ---- diabetes risk score (regression) -------------------------------------------------------
DIABETES_CSV = DATA_DIR / "diabetes_dataset.csv"
DIABETES_TARGET = "diabetes_risk_score"
# Diagnoses made later; they are outcomes, not inputs to a risk score.
DIABETES_OUTCOMES = ["diabetes_stage", "diagnosed_diabetes"]
DIABETES_ORDINAL = {
    "income_level": ["Low", "Lower-Middle", "Middle", "Upper-Middle", "High"],
    "education_level": ["No formal", "Highschool", "Graduate", "Postgraduate"],
}
DIABETES_NOMINAL = ["gender", "ethnicity", "employment_status", "smoking_status"]

# ---- MovieLens 1M (ranking) -----------------------------------------------------------------
# Not redistributable: download https://grouplens.org/datasets/movielens/1m/ into data/ml-1m/.
MOVIELENS_DIR = DATA_DIR / "ml-1m"
RATING_TO_RELEVANCE = {1: 0, 2: 0, 3: 1, 4: 2, 5: 3}
