"""Row-wise feature engineering (nothing is learned from the data, so it is leakage-free).

SVMs are distance-based, so heavy-tailed money columns get a signed log transform before
scaling; otherwise a handful of huge balances dominate every kernel distance.
"""

import numpy as np
import pandas as pd

from . import config


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def bank_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.drop(columns=[c for c in config.BANK_LEAK if c in X]).copy()
    X["balance_log"] = signed_log(X["balance"])
    X["campaign_log"] = np.log1p(X["campaign"])
    X["previous_log"] = np.log1p(X["previous"])
    # pdays = -1 means "never contacted before": split it into a flag and a clean number.
    X["contacted_before"] = (X["pdays"] != -1).astype(int)
    X["days_since_contact"] = X["pdays"].where(X["pdays"] != -1, 0)
    return X.drop(columns=["balance", "campaign", "previous", "pdays"])


def credit_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["LIMIT_BAL_log"] = np.log1p(X["LIMIT_BAL"])
    for c in config.BILL:
        X[f"{c}_log"] = signed_log(X[c])
    for c in config.PAID:
        X[f"{c}_log"] = np.log1p(X[c])
    X["utilisation"] = (X["BILL_AMT1"] / X["LIMIT_BAL"]).clip(-1, 3)
    X["months_late"] = (X[config.PAY_STATUS] > 0).sum(axis=1)
    return X.drop(columns=["LIMIT_BAL"] + config.BILL + config.PAID)
