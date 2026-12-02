import numpy as np
import pytest

from src import config, data
from src.evaluation import binary_metrics
from src.pipelines import make_pipeline, svm


@pytest.fixture(scope="module")
def bank_sample():
    X, y = data.xy(data.load_bank(), config.BANK_TARGET)
    return data.tuning_sample(X, y, 2000)


def test_tuning_sample_is_stratified(bank_sample):
    X, y = bank_sample
    assert len(X) == 2000
    assert abs(y.mean() - 0.117) < 0.01


def test_scaler_is_fitted_on_training_rows_only(bank_sample):
    X, y = bank_sample
    pipe = make_pipeline("bank", svm("linear")).fit(X.iloc[:1500], y.iloc[:1500])
    scaler = pipe.named_steps["pre"].named_transformers_["num"]
    train_feats = pipe.named_steps["features"].transform(X.iloc[:1500])[config.BANK_NUM]
    assert np.allclose(scaler.mean_, train_feats.mean().values)


def test_binary_metrics_perfect_and_chance():
    y = np.array([0, 0, 1, 1])
    assert binary_metrics(y, np.array([-2, -1, 1, 2]))["roc_auc"] == 1.0
    assert binary_metrics(y, np.zeros(4))["roc_auc"] == 0.5


def test_credit_codes_are_merged():
    df = data.load_credit()
    assert set(df["EDUCATION"].unique()) <= {1, 2, 3, 4}
    assert set(df["MARRIAGE"].unique()) <= {1, 2, 3}
    assert "ID" not in df
