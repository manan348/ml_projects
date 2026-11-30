"""Random forest regression: California housing prices.

Same data and split as ../4_decision_tree, so the forest compares directly with a single tree:
  1. split first (80/20, stratified on income bands);
  2. compare 3 forest variants with 5-fold CV on the training set;
  3. score the best variant once on the test set.

Run:  python train_regressor.py [--fast] [--track] [--out DIR]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate

from src import config, data, plots, tracking
from src.metrics import rmse
from src.pipelines import housing_model, log_target, rf_regressor

SEARCH_SPACE = {"max_features": [0.33, 0.5, 0.7, 1.0], "min_samples_leaf": [1, 2, 4, 8],
                "max_depth": [None, 20, 30], "max_samples": [None, 0.7]}


def search(model, prefix, X_tr, y_tr, cv, n_iter):
    return RandomizedSearchCV(model, {f"{prefix}{k}": v for k, v in SEARCH_SPACE.items()}, n_iter=n_iter, cv=cv,
                              random_state=config.SEED, scoring="neg_root_mean_squared_error",
                              n_jobs=1).fit(X_tr, y_tr)


def oob_curve(model, X_tr, y_tr):
    """Out-of-bag RMSE as trees are added (raw target)."""
    pipe = model.regressor if isinstance(model, TransformedTargetRegressor) else model
    Xt = clone(pipe[:-1]).fit_transform(X_tr, y_tr)
    m = clone(pipe.named_steps["rf"]).set_params(warm_start=True, oob_score=True)
    grid, oob = [25, 50, 100, 200, 300, 500], []
    for n in grid:
        m.set_params(n_estimators=n).fit(Xt, y_tr)
        oob.append(rmse(y_tr, m.oob_prediction_))
    print("OOB RMSE by number of trees:", dict(zip(grid, np.round(oob, 0))))
    return dict(zip(grid, np.round(oob, 0).tolist()))


def main(fast: bool, track: bool, out_dir: Path):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    plots.set_style()

    X, y = data.load_housing()
    print(f"Rows: {len(X):,} | missing total_bedrooms: {X['total_bedrooms'].isna().sum()} "
          f"| target capped at 500,001 for {(y >= 500_000).mean():.1%} of rows")
    numeric_cols = [c for c in X.columns if c not in config.HOUSING_CAT]
    X_tr, X_te, y_tr, y_te = data.housing_split(X, y)
    print(f"Train {len(X_tr):,} / test {len(X_te):,}")

    cv = KFold(5, shuffle=True, random_state=config.SEED)
    n_trees, n_iter = (100, 4) if fast else (300, 15)

    # variants
    variants = {"A: default forest": housing_model(rf_regressor(n_trees), numeric_cols)}
    gs_b = search(housing_model(rf_regressor(n_trees), numeric_cols), "rf__", X_tr, y_tr, cv, n_iter)
    variants["B: tuned forest"] = gs_b.best_estimator_
    print("B best params:", gs_b.best_params_)
    gs_c = search(log_target(housing_model(rf_regressor(n_trees), numeric_cols)), "regressor__rf__",
                  X_tr, y_tr, cv, n_iter)
    variants["C: tuned forest, log target"] = gs_c.best_estimator_
    print("C best params:", gs_c.best_params_)

    rows = []
    for name, model in variants.items():
        r = cross_validate(model, X_tr, y_tr, cv=cv, scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"},
                           return_train_score=True, n_jobs=1)
        rows.append({"variant": name, "cv_rmse": -r["test_rmse"].mean(), "cv_rmse_std": r["test_rmse"].std(),
                     "cv_r2": r["test_r2"].mean(), "train_r2": r["train_r2"].mean()})
    comp = pd.DataFrame(rows).set_index("variant")
    print("\nCross-validation comparison (training set only):\n", comp.round(3).to_string())
    plots.regression_comparison(comp, config.DECISION_TREE_TEST["test_rmse"], out_dir)

    best_name = comp["cv_rmse"].idxmin()
    oob = oob_curve(variants[best_name], X_tr, y_tr)

    # final model, scored once on the test set
    def scores(model):
        p_tr, p_te = model.predict(X_tr), model.predict(X_te)
        return {"train_r2": r2_score(y_tr, p_tr), "test_r2": r2_score(y_te, p_te),
                "train_rmse": rmse(y_tr, p_tr), "test_rmse": rmse(y_te, p_te),
                "test_mae": mean_absolute_error(y_te, p_te)}, p_te

    base_scores, _ = scores(clone(variants["A: default forest"]).fit(X_tr, y_tr))
    final = clone(variants[best_name]).fit(X_tr, y_tr)
    final_scores, pred = scores(final)
    print(f"\nSelected: {best_name}")
    print(pd.DataFrame({"baseline A": base_scores, "final": final_scores,
                        "decision tree (folder 4)": config.DECISION_TREE_TEST}).round(3).to_string())
    plots.actual_vs_predicted(y_te, pred, final_scores["test_r2"], out_dir)

    pi = permutation_importance(final, X_te, y_te, scoring="neg_root_mean_squared_error",
                                n_repeats=5, random_state=config.SEED, n_jobs=1)
    imp = pd.Series(pi.importances_mean, index=X_te.columns)
    plots.regression_importance(imp, out_dir)

    metrics = {"selected_variant": best_name,
               "best_params_B": gs_b.best_params_, "best_params_C": gs_c.best_params_,
               "cv_comparison": comp.round(4).reset_index().to_dict(orient="records"),
               "oob_rmse_by_trees": oob, "baseline_test": base_scores, "final_test": final_scores,
               "decision_tree_test": config.DECISION_TREE_TEST,
               "permutation_importance_usd": imp.sort_values(ascending=False).round(0).to_dict(),
               "runtime_s": round(time.time() - t0)}
    (out_dir / "regression_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(f"\nFigures and metrics written to {out_dir} ({time.time() - t0:.0f}s)")

    best_params = {"B": gs_b.best_params_, "C": gs_c.best_params_}.get(best_name[0], {})
    with tracking.tracking(track, "random-forest-regression", best_name):
        tracking.log_params({"variant": best_name, **best_params})
        tracking.log_metrics({f"final_{k}": v for k, v in final_scores.items()})
        tracking.log_metrics({f"baseline_{k}": v for k, v in base_scores.items()})
        tracking.log_artifacts(out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="fewer trees / search iterations (quick check)")
    ap.add_argument("--track", action="store_true", help="log the run to MLflow (DagsHub if configured)")
    ap.add_argument("--out", type=Path, default=config.OUTPUT_DIR, help="output folder (default: outputs/)")
    args = ap.parse_args()
    main(args.fast, args.track, args.out)
