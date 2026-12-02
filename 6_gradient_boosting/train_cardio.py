"""Cardiovascular disease: compare four gradient boosting libraries with logistic regression.

  1. remove impossible records, stratified 80/20 split;
  2. tune each model with a randomised search (5-fold CV on the training set, ROC-AUC);
  3. refit, score the test set once; check metrics per gender and age group;
  4. permutation importance of the best model.

Run:  python train_cardio.py [--iter N] [--out DIR]
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.inspection import permutation_importance

from src import config, data, plots
from src.evaluation import classification_metrics, metrics_by_group, tune
from src.models import CARDIO_MODELS


def main(n_iter: int, out_dir: Path):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    plots.set_style()

    X, y, report = data.load_cardio()
    print("Cleaning:", report)
    X_tr, X_te, y_tr, y_te = data.split(X, y)
    print(f"Train {len(X_tr):,} / test {len(X_te):,}")

    rows, probs, params = {}, {}, {}
    for name, (make, space) in CARDIO_MODELS.items():
        print(f"\n[{name}]")
        model, cv_auc, params[name] = tune(make, space, X_tr, y_tr, "roc_auc", n_iter=n_iter)
        t = time.time()
        model.fit(X_tr, y_tr)
        probs[name] = model.predict_proba(X_te)[:, 1]
        rows[name] = {"cv_roc_auc": cv_auc, **classification_metrics(y_te, probs[name]), "fit_s": time.time() - t}
        if name != "Logistic regression":
            rows[name]["model"] = model
        print(f"    test ROC-AUC {rows[name]['roc_auc']:.4f} | accuracy {rows[name]['accuracy']:.4f}")

    table = pd.DataFrame({k: {m: v for m, v in r.items() if m != "model"} for k, r in rows.items()}).T
    print("\nTest set (scored once):\n", table.round(4).to_string())
    best = table.drop(index="Logistic regression")["roc_auc"].idxmax()

    age = pd.cut(X_te["age"] / 365.25, [0, 45, 55, 100], labels=["<45", "45-54", "55+"]).rename("age")
    gender = X_te["gender"].map({1: "women", 2: "men"}).rename("gender")
    by_age, by_gender = metrics_by_group(y_te, probs[best], age), metrics_by_group(y_te, probs[best], gender)
    print(f"\n{best} by gender:\n", by_gender.round(3).to_string(), f"\n\n{best} by age:\n", by_age.round(3).to_string())

    pi = permutation_importance(rows[best]["model"], X_te, y_te, scoring="roc_auc", n_repeats=5,
                                random_state=config.SEED, n_jobs=1)
    imp = pd.Series(pi.importances_mean, index=X_te.columns).sort_values(ascending=False)
    imp = imp.rename({"age": "age (days)"})

    plots.bar_comparison(table["roc_auc"], out_dir, "cardio_model_comparison.png",
                         "Cardiovascular disease: test ROC-AUC", "ROC-AUC",
                         highlight=["GB", "XGBoost", "LightGBM", "CatBoost"])
    plots.roc_curves(y_te, probs, out_dir, "cardio_roc_curves.png", "Cardiovascular disease: ROC curves (test)")
    plots.importance(imp, out_dir, "cardio_feature_importance.png", f"{best}: permutation importance (test)",
                     "drop in ROC-AUC when shuffled")

    metrics = {"cleaning": report, "rows": {"train": len(X_tr), "test": len(X_te)}, "best_params": params,
               "test": table.round(4).to_dict(orient="index"), "best_model": best,
               "by_gender": by_gender.round(4).reset_index().to_dict(orient="records"),
               "by_age": by_age.round(4).reset_index().to_dict(orient="records"),
               "permutation_importance": imp.round(4).to_dict(), "runtime_s": round(time.time() - t0)}
    (out_dir / "cardio_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(f"\nWritten to {out_dir} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iter", type=int, default=8, help="random-search iterations per model")
    ap.add_argument("--out", type=Path, default=config.OUTPUT_DIR)
    args = ap.parse_args()
    main(args.iter, args.out)
