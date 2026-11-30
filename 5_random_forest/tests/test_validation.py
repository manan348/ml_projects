import numpy as np
import pandas as pd

from src.validation import date_folds


def _dates(n_days=200, stations=3):
    days = pd.date_range("2010-01-01", periods=n_days, freq="D")
    return pd.Series(np.repeat(days, stations))


def test_folds_are_ordered_in_time_with_a_gap():
    dates = _dates()
    for tr, va in date_folds(dates, n_splits=4, gap_days=7):
        assert dates.iloc[tr].max() + pd.Timedelta(days=7) <= dates.iloc[va].min()


def test_a_day_is_never_split_across_train_and_validation():
    dates = _dates()
    for tr, va in date_folds(dates, n_splits=4):
        assert not set(dates.iloc[tr]) & set(dates.iloc[va])
        # every station of a validation day is in the validation fold
        assert len(va) % 3 == 0


def test_training_window_expands():
    sizes = [len(tr) for tr, _ in date_folds(_dates(), n_splits=4)]
    assert sizes == sorted(sizes)
