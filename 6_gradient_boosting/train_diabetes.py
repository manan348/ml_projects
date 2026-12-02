"""Diabetes risk score: linear regression vs three gradient boosting libraries.

  1. 80/20 split of all 100k rows (later diagnoses excluded from the features);
  2. tune each model with a randomised search (3-fold CV on the training set, RMSE);
  3. refit and score the test set once.

Run:  python train_diabetes.py [--iter N] [--out DIR]
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.inspection import permutation_importance

from src import config, data, plots
from src.evaluation import regression_metrics, tune
from src.models import DIABETES_MODELS


def main(n_iter: int, out_dir: Path):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    plots.set_style()

    X, y = data.load_diabetes()
    X_tr, X_te, y_tr, y_te = data.split(X, y, stratify=False)
    print(f"Train {len(X_tr):,} / test {len(X_te):,}")

    rows, preds, params, models = {}, {}, {}, {}
    for name, (make, space) in DIABETES_MODELS.items():
        print(f"\n[{name}]")
        model, cv, params[name] = tune(make, space, X_tr, y_tr, "neg_root_mean_squared_error",
                                       classification=False, n_iter=n_iter, folds=3)
        model.fit(X_tr, y_tr)
        preds[name] = model.predict(X_te)
        models[name] = model
        rows[name] = {"cv_rmse": -cv, **regression_metrics(y_te, preds[name])}
        print(f"    test RMSE {rows[name]['rmse']:.4f} | R² {rows[name]['r2']:.4f}")

    table = pd.DataFrame(rows).T
    print("\nTest set (scored once):\n", table.round(4).to_string())
    best = table["rmse"].idxmin()

    sub = X_te.sample(5000, random_state=config.SEED).index
    pi = permutation_importance(models[best], X_te.loc[sub], y_te.loc[sub],
                                scoring="neg_root_mean_squared_error", n_repeats=3, random_state=config.SEED)
    imp = pd.Series(pi.importances_mean, index=X_te.columns).sort_values(ascending=False).head(12)

    plots.bar_comparison(table["rmse"], out_dir, "diabetes_model_comparison.png",
                         "Diabetes risk score: test RMSE (lower is better)", "RMSE",
                         highlight=["GB", "XGBoost", "LightGBM"], lower_is_better=True)
    plots.actual_vs_predicted(y_te, preds[best], rows[best]["r2"], out_dir, "diabetes_actual_vs_predicted.png",
                              f"{best} (test)")

    metrics = {"rows": {"train": len(X_tr), "test": len(X_te)}, "best_params": params,
               "test": table.round(5).to_dict(orient="index"), "best_model": best,
               "permutation_importance_rmse": imp.round(4).to_dict(), "runtime_s": round(time.time() - t0)}
    (out_dir / "diabetes_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(f"\nTop features for {best}:\n", imp.round(3).to_string())
    print(f"\nWritten to {out_dir} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iter", type=int, default=6, help="random-search iterations per model")
    ap.add_argument("--out", type=Path, default=config.OUTPUT_DIR)
    args = ap.parse_args()
    main(args.iter, args.out)
