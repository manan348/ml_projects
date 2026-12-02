"""Pipelines: features -> scaling + one-hot -> model. Scaling is fitted on training folds only
(the notebooks fitted a second scaler on the test set, which leaks and mis-scales it)."""

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC, LinearSVC

from . import config
from .features import bank_features, credit_features

DATASETS = {
    "bank": (bank_features, config.BANK_NUM, config.BANK_CAT),
    "credit": (credit_features, config.CREDIT_NUM, config.CREDIT_CAT),
}


def make_pipeline(dataset: str, model) -> Pipeline:
    feature_fn, num, cat = DATASETS[dataset]
    pre = ColumnTransformer(
        [("num", StandardScaler(), num),
         ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), cat)],
        verbose_feature_names_out=False)
    return Pipeline([("features", FunctionTransformer(feature_fn)), ("pre", pre), ("model", model)])


def svm(kernel: str, **params):
    """Kernel SVM with balanced class weights (both targets are imbalanced)."""
    if kernel == "linear":
        return LinearSVC(class_weight="balanced", max_iter=20000, random_state=config.SEED, **params)
    return SVC(kernel=kernel, class_weight="balanced", cache_size=1000, random_state=config.SEED, **params)


def logistic():
    return LogisticRegression(class_weight="balanced", max_iter=2000)


# Search spaces (prefixed for the pipeline) per kernel.
GRIDS = {
    "linear": {"model__C": [0.01, 0.1, 1.0]},
    "rbf": {"model__C": [0.5, 1, 5, 10], "model__gamma": ["scale", 0.01, 0.05]},
    "poly": {"model__C": [0.1, 1, 5], "model__degree": [2, 3], "model__gamma": ["scale", 0.05],
             "model__coef0": [0.0, 1.0]},
    "sigmoid": {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01], "model__coef0": [0.0, 0.5]},
}
