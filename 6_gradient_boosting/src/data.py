"""Loading, cleaning and splitting."""

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


# ---- cardio ---------------------------------------------------------------------------------
def load_cardio(path=config.CARDIO_CSV):
    """All 70,000 records, minus data-entry errors. Returns (X, y, cleaning_report).

    Removing rows by fixed physiological rules learns nothing from the data, so it is safe to
    do before the split. (The notebooks kept e.g. ap_hi = 16020 and ap_hi < ap_lo, and used
    only the first 30,000 rows.)
    """
    df = pd.read_csv(path, sep=";").drop(columns="id")
    report = {"rows_raw": len(df)}
    ok = pd.Series(True, index=df.index)
    for col, (lo, hi) in config.CARDIO_VALID.items():
        bad = ~df[col].between(lo, hi)
        report[f"out_of_range_{col}"] = int(bad.sum())
        ok &= ~bad
    bad_order = df["ap_hi"] < df["ap_lo"]
    report["systolic_below_diastolic"] = int(bad_order.sum())
    ok &= ~bad_order
    df = df[ok]
    report["exact_duplicates"] = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    report["rows_clean"] = len(df)
    return df.drop(columns=config.CARDIO_TARGET), df[config.CARDIO_TARGET], report


# ---- diabetes -------------------------------------------------------------------------------
def load_diabetes(path=config.DIABETES_CSV):
    df = pd.read_csv(path)
    X = df.drop(columns=[config.DIABETES_TARGET] + config.DIABETES_OUTCOMES)
    return X, df[config.DIABETES_TARGET]


def split(X, y, stratify=True):
    return train_test_split(X, y, test_size=config.TEST_SIZE, random_state=config.SEED,
                            stratify=y if stratify else None)


# ---- MovieLens ------------------------------------------------------------------------------
def load_movielens(folder=config.MOVIELENS_DIR):
    if not (folder / "ratings.dat").exists():
        raise SystemExit(f"MovieLens 1M not found in {folder}. Download it from "
                         "https://grouplens.org/datasets/movielens/1m/ and unzip it there (it may not be redistributed).")
    kw = dict(sep="::", engine="python", encoding="latin1")
    ratings = pd.read_csv(folder / "ratings.dat", names=["userId", "movieId", "rating", "timestamp"], **kw)
    users = pd.read_csv(folder / "users.dat", names=["userId", "gender", "age", "occupation", "zip"], **kw)
    movies = pd.read_csv(folder / "movies.dat", names=["movieId", "title", "genres"], **kw)
    return ratings, users, movies
