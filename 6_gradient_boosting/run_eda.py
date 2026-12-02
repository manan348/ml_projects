"""EDA reports for the three datasets -> outputs/eda_*.md (+ one figure each).
MovieLens is skipped (with a message) if data/ml-1m/ has not been downloaded.

Run:  python run_eda.py [--out DIR]
"""

import argparse
from pathlib import Path

import pandas as pd

from src import config, data, eda, plots


def cardio(out_dir):
    raw = pd.read_csv(config.CARDIO_CSV, sep=";")
    X, y, rep = data.load_cardio()
    Xf = X.assign(age_years=X["age"] / 365.25, bmi=X["weight"] / (X["height"] / 100) ** 2,
                  pulse_pressure=X["ap_hi"] - X["ap_lo"]).drop(columns="age")
    notes = [
        f"Raw data: {rep['rows_raw']:,} rows. Removed as data-entry errors: systolic BP outside 70-250 "
        f"({rep['out_of_range_ap_hi']}), diastolic outside 40-200 ({rep['out_of_range_ap_lo']}), height outside "
        f"120-220 cm ({rep['out_of_range_height']}), weight outside 30-200 kg ({rep['out_of_range_weight']}), "
        f"systolic below diastolic ({rep['systolic_below_diastolic']}), plus {rep['exact_duplicates']} duplicates "
        f"-> {rep['rows_clean']:,} rows. Raw ap_hi ranged {raw['ap_hi'].min()} to {raw['ap_hi'].max():,}.",
        "The notebooks used only the first 30,000 rows and clipped blood pressure instead of removing impossible values.",
        "`age` is in days; it becomes `age_years`. BMI and pulse pressure (systolic - diastolic) are added.",
        "`gender` 1 = women, 2 = men; test metrics are checked per gender and age group.",
    ]
    return eda.profile(Xf, y, "Cardiovascular disease", "cardio", out_dir, notes,
                       group_cols=["gender", "age_years", "cholesterol"])


def diabetes(out_dir):
    df = pd.read_csv(config.DIABETES_CSV)
    X, y = data.load_diabetes()
    notes = [
        f"{len(df):,} rows (the notebooks used 10,000-20,000). The data is synthetic.",
        "`diabetes_stage` and `diagnosed_diabetes` are later diagnoses, not inputs to a risk score: they are excluded.",
        "No missing values. Income and education are ordered categories and get their rank; other categories "
        "are encoded inside the model pipeline.",
        "The notebooks capped and log-transformed the target before splitting; here the target is left as is.",
    ]
    return eda.profile(X, y, "Diabetes risk score", "diabetes", out_dir, notes,
                       group_cols=["family_history_diabetes", "age", "gender"])


def main(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    plots.set_style()
    (out_dir / "eda_cardio.md").write_text(cardio(out_dir), encoding="utf-8")
    (out_dir / "eda_diabetes.md").write_text(diabetes(out_dir), encoding="utf-8")
    if (config.MOVIELENS_DIR / "ratings.dat").exists():
        (out_dir / "eda_movielens.md").write_text(eda.movielens_profile(*data.load_movielens(), out_dir),
                                                  encoding="utf-8")
    else:
        print(f"MovieLens not found in {config.MOVIELENS_DIR}: skipped (see README).")
    print(f"EDA reports written to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=config.OUTPUT_DIR)
    main(ap.parse_args().out)
