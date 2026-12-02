"""Loading and splitting."""

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_bank(path=config.BANK_CSV) -> pd.DataFrame:
    """Full bank-marketing data (45,211 calls). The original notebooks used only the first
    20,000 rows, which cover May-August 2008 and contain no previously contacted clients."""
    return pd.read_csv(path, sep=";")


def load_credit(path=config.CREDIT_CSV) -> pd.DataFrame:
    """Credit-card default data with undocumented category codes merged into 'other'."""
    df = pd.read_csv(path)
    df = df.rename(columns={"default payment next month": config.CREDIT_TARGET})
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})  # 4 = other
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})                  # 3 = other
    return df.drop(columns="ID")


def xy(df: pd.DataFrame, target: str):
    y = df[target]
    if y.dtype == object:
        y = y.eq("yes")
    return df.drop(columns=target), y.astype(int)


def split(X, y, test_size=config.TEST_SIZE):
    """Stratified random split; everything learned from data is fitted on the training part only."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=config.SEED)


def tuning_sample(X, y, n: int):
    """Stratified subsample of the TRAINING set for hyperparameter search (kernel SVMs scale
    roughly quadratically with rows, so the search runs on a sample and the winner is refit on all)."""
    if n >= len(X):
        return X, y
    Xs, _, ys, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=config.SEED)
    return Xs, ys
