"""Model pipelines. Every learned step (imputation, encoding, SMOTE) sits inside the pipeline,
so it is fitted on training folds only.

Trees split on thresholds, so there is no scaling, log transform or outlier capping for the
forests: monotonic transforms cannot move a split, they only add leakage risk.
"""

import numpy as np
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config
from .features import add_housing_ratios, add_weather_features


# ---- weather classification -------------------------------------------------------------------
def weather_preprocessor(onehot=False, scale=False) -> ColumnTransformer:
    """Median imputation + missing flags for numbers; a 'missing' category for categoricals.

    Output column order is fixed: numeric, flags, categorical (SMOTENC relies on it).
    """
    num = SimpleImputer(strategy="median")
    if scale:
        num = Pipeline([("imp", num), ("scale", StandardScaler())])
    enc = (OneHotEncoder(handle_unknown="ignore", sparse_output=False) if onehot
           else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    cat = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")), ("enc", enc)])
    return ColumnTransformer(
        [("num", num, config.WEATHER_NUM),
         ("flag", MissingIndicator(features="all"), config.WEATHER_FLAGGED),
         ("cat", cat, config.WEATHER_CAT)],
        verbose_feature_names_out=False)


def rf_classifier(n_estimators=200, **kw) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=n_estimators, n_jobs=-1, random_state=config.SEED, **kw)


def weather_model(clf, smote=False, onehot=False, scale=False) -> ImbPipeline:
    """features -> preprocessing -> [SMOTENC] -> classifier."""
    steps = [("features", FunctionTransformer(add_weather_features)),
             ("pre", weather_preprocessor(onehot, scale))]
    if smote:
        first_cat = len(config.WEATHER_NUM) + len(config.WEATHER_FLAGGED)
        cat_idx = list(range(first_cat, first_cat + len(config.WEATHER_CAT)))
        steps.append(("smote", SMOTENC(categorical_features=cat_idx, random_state=config.SEED)))
    steps.append(("clf", clf))
    return ImbPipeline(steps)


# ---- housing regression -----------------------------------------------------------------------
def housing_model(forest: RandomForestRegressor, numeric_cols) -> Pipeline:
    """ratios -> median imputation + one-hot ocean_proximity -> forest."""
    pre = ColumnTransformer(
        [("num", SimpleImputer(strategy="median"), list(numeric_cols) + config.HOUSING_RATIOS),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), config.HOUSING_CAT)],
        verbose_feature_names_out=False)
    return Pipeline([("ratios", FunctionTransformer(add_housing_ratios)), ("pre", pre), ("rf", forest)])


def rf_regressor(n_estimators=300, **kw) -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=n_estimators, n_jobs=-1, random_state=config.SEED, **kw)


def log_target(model) -> TransformedTargetRegressor:
    """Fit on log1p(price), predict back in dollars."""
    return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
