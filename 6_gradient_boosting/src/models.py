"""Model pipelines and search spaces.

Boosted trees need no scaling, log transforms or outlier capping (splits are threshold-based);
the linear baselines get scaling inside their pipeline.
"""

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from . import config
from .features import cardio_features, diabetes_ordinal

SEED = config.SEED


# ---- cardio -----------------------------------------------------------------------------------
def cardio_pipeline(model, scale=False) -> Pipeline:
    steps = [("features", FunctionTransformer(cardio_features))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps + [("model", model)])


CARDIO_MODELS = {
    "Logistic regression": (lambda: cardio_pipeline(LogisticRegression(max_iter=2000), scale=True), {}),
    "scikit-learn GB": (
        lambda: cardio_pipeline(GradientBoostingClassifier(random_state=SEED)),
        {"model__n_estimators": [200, 400], "model__learning_rate": [0.05, 0.1],
         "model__max_depth": [2, 3, 4], "model__subsample": [0.8, 1.0]}),
    "XGBoost": (
        lambda: cardio_pipeline(XGBClassifier(random_state=SEED, n_jobs=1, tree_method="hist")),
        {"model__n_estimators": [200, 400, 800], "model__learning_rate": [0.03, 0.05, 0.1],
         "model__max_depth": [3, 4, 5], "model__subsample": [0.8, 1.0], "model__colsample_bytree": [0.8, 1.0],
         "model__min_child_weight": [1, 5, 20]}),
    "LightGBM": (
        lambda: cardio_pipeline(LGBMClassifier(random_state=SEED, n_jobs=1, verbose=-1)),
        {"model__n_estimators": [200, 400, 800], "model__learning_rate": [0.03, 0.05, 0.1],
         "model__num_leaves": [7, 15, 31], "model__min_child_samples": [20, 50, 100],
         "model__subsample": [0.8, 1.0], "model__subsample_freq": [1], "model__colsample_bytree": [0.8, 1.0]}),
    "CatBoost": (
        lambda: cardio_pipeline(CatBoostClassifier(random_seed=SEED, verbose=0, thread_count=1)),
        {"model__iterations": [300, 600], "model__learning_rate": [0.03, 0.05, 0.1],
         "model__depth": [4, 6], "model__l2_leaf_reg": [1, 3, 10]}),
}


# ---- diabetes ---------------------------------------------------------------------------------
def diabetes_pipeline(model, linear=False) -> Pipeline:
    """Ordinal ranks for ordered categories; one-hot (linear) or ordinal codes (trees) for the rest."""
    if linear:
        cat = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    else:
        cat = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    pre = ColumnTransformer([("cat", cat, config.DIABETES_NOMINAL)], remainder="passthrough",
                            verbose_feature_names_out=False)
    steps = [("ordinal", FunctionTransformer(diabetes_ordinal)), ("pre", pre)]
    if linear:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps + [("model", model)])


DIABETES_MODELS = {
    "Linear regression": (lambda: diabetes_pipeline(LinearRegression(), linear=True), {}),
    "scikit-learn GB": (
        lambda: diabetes_pipeline(GradientBoostingRegressor(random_state=SEED, subsample=0.5)),
        {"model__n_estimators": [300, 600], "model__learning_rate": [0.05, 0.1], "model__max_depth": [3, 4]}),
    "XGBoost": (
        lambda: diabetes_pipeline(XGBRegressor(random_state=SEED, n_jobs=1, tree_method="hist")),
        {"model__n_estimators": [300, 600, 1000], "model__learning_rate": [0.03, 0.05, 0.1],
         "model__max_depth": [3, 4, 6], "model__subsample": [0.8, 1.0], "model__colsample_bytree": [0.8, 1.0]}),
    "LightGBM": (
        lambda: diabetes_pipeline(LGBMRegressor(random_state=SEED, n_jobs=1, verbose=-1)),
        {"model__n_estimators": [300, 600, 1000], "model__learning_rate": [0.03, 0.05, 0.1],
         "model__num_leaves": [15, 31, 63], "model__min_child_samples": [20, 50],
         "model__subsample": [0.8, 1.0], "model__subsample_freq": [1], "model__colsample_bytree": [0.8, 1.0]}),
}
