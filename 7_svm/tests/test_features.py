import numpy as np
import pandas as pd

from src.features import bank_features, credit_features, signed_log


def test_signed_log_keeps_sign_and_zero():
    out = signed_log(np.array([-100.0, 0.0, 100.0]))
    assert out[0] == -out[2] and out[1] == 0


def test_bank_features_drop_leak_and_split_pdays():
    X = pd.DataFrame({"age": [30, 40], "balance": [-50, 1000], "day": [5, 6], "duration": [100, 200],
                      "campaign": [1, 3], "pdays": [-1, 20], "previous": [0, 2]})
    out = bank_features(X)
    assert "duration" not in out and "pdays" not in out
    assert out["contacted_before"].tolist() == [0, 1]
    assert out["days_since_contact"].tolist() == [0, 20]
    assert out["balance_log"].iloc[0] < 0


def test_credit_features_counts_late_months():
    row = {"LIMIT_BAL": 10000, "AGE": 30, **{f"PAY_{i}": 0 for i in (0, 2, 3, 4, 5, 6)},
           **{f"BILL_AMT{i}": 5000 for i in range(1, 7)}, **{f"PAY_AMT{i}": 100 for i in range(1, 7)}}
    row["PAY_0"], row["PAY_2"] = 2, 1
    out = credit_features(pd.DataFrame([row]))
    assert out.loc[0, "months_late"] == 2
    assert out.loc[0, "utilisation"] == 0.5
    assert "LIMIT_BAL" not in out and "BILL_AMT1" not in out
