"""Random forest classification: will it rain tomorrow? (weatherAUS)

Steps (each choice follows from a finding in outputs/eda_summary.md, see run_eda.py):
  1. drop unlabelled rows; split by date (train on the past, test on the last ~20 %);
  2. cross-validate baselines and forest variants on expanding date-based folds;
  3. tune the best forest set-up on PR-AUC;
  4. pick the decision threshold on out-of-fold training predictions;
  5. refit, score the test set once, break it down by climate group, season and station.

Run:  python train_classifier.py [--fast] [--track] [--out DIR]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import RandomizedSearchCV

from src import config, data, plots, tracking
from src.metrics import best_f1_threshold, classification_metrics, metrics_by_group
from src.pipelines import rf_classifier, weather_model
from src.validation import cv_model, cv_rule, date_folds, oof_proba

LOGREG = "Logistic regression (scaled, one-hot)"


def build_variants(n_trees: int) -> dict:
    return {
        LOGREG: weather_model(LogisticRegression(max_iter=2000, class_weight="balanced"), onehot=True, scale=True),
        "A: RF, no rebalancing": weather_model(rf_classifier(n_trees, min_samples_leaf=2)),
        "A2: RF, one-hot encoding": weather_model(rf_classifier(n_trees, min_samples_leaf=2), onehot=True),
        "B: RF, class_weight=balanced_subsample": weather_model(
            rf_classifier(n_trees, min_samples_leaf=2, class_weight="balanced_subsample")),
        "C: RF + SMOTENC (inside each fold)": weather_model(rf_classifier(n_trees, min_samples_leaf=2), smote=True),
    }


def tune(base, X_tr, y_tr, folds, fast: bool) -> dict:
    dist = {"clf__n_estimators": [100] if fast else [200, 300],
            "clf__max_depth": [None, 16, 24, 32],
            "clf__min_samples_leaf": [1, 2, 5, 10, 20],
            "clf__max_features": ["sqrt", 0.3, 0.5],
            "clf__max_samples": [None, 0.5, 0.8]}
    search = RandomizedSearchCV(base, dist, n_iter=4 if fast else 12, scoring="average_precision",
                                cv=folds, random_state=config.SEED, n_jobs=1, refit=False, verbose=1)
    t = time.time()
    search.fit(X_tr, y_tr)
    print(f"Best params: {search.best_params_} (CV PR-AUC {search.best_score_:.3f}, {time.time() - t:.0f}s)")
    return search.best_params_


def diagnostics(model, X_tr, y_tr, folds):
    """Trees curve and learning curve on the last CV fold (numbers only, saved to the metrics JSON)."""
    tr, va = folds[-1]
    has_smote = "smote" in model.named_steps
    pre = clone(model)[:-1]
    if has_smote:
        Xt, yt = pre.fit_resample(X_tr.iloc[tr], y_tr.iloc[tr])
        Xv = pre[:-1].transform(X_tr.iloc[va])
    else:
        Xt, yt = pre.fit_transform(X_tr.iloc[tr], y_tr.iloc[tr]), y_tr.iloc[tr]
        Xv = pre.transform(X_tr.iloc[va])

    grid, trees = [25, 50, 100, 200, 300, 400], []
    m = clone(model.named_steps["clf"]).set_params(warm_start=True)
    for n in grid:
        m.set_params(n_estimators=n).fit(Xt, yt)
        trees.append(average_precision_score(y_tr.iloc[va], m.predict_proba(Xv)[:, 1]))
    print("\nValidation PR-AUC by number of trees:", dict(zip(grid, np.round(trees, 3))))

    lc = []
    for frac in [0.1, 0.25, 0.5, 1.0]:  # most recent fraction of the training block
        idx = tr[-int(len(tr) * frac):]
        mdl = clone(model).fit(X_tr.iloc[idx], y_tr.iloc[idx])
        lc.append({"train_rows": len(idx),
                   "train_pr_auc": average_precision_score(y_tr.iloc[idx], mdl.predict_proba(X_tr.iloc[idx])[:, 1]),
                   "val_pr_auc": average_precision_score(y_tr.iloc[va], mdl.predict_proba(X_tr.iloc[va])[:, 1])})
    lc = pd.DataFrame(lc)
    print("\nLearning curve:\n", lc.round(3).to_string(index=False))
    return dict(zip(grid, np.round(trees, 4).tolist())), lc


def main(fast: bool, track: bool, out_dir: Path):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    plots.set_style()

    # 1. data and time-based split
    X, y, n_dropped = data.load_weather_labelled()
    print(f"Rows: {len(X) + n_dropped:,} -> {len(X):,} after dropping {n_dropped:,} rows with no label")
    X_tr, X_te, y_tr, y_te, cutoff = data.time_split(X, y)
    split_info = data.describe_split(X_tr, X_te, y_tr, y_te, cutoff)
    print(json.dumps(split_info, indent=2))
    climate = data.climate_groups(X_tr, y_tr)
    mix = pd.DataFrame({"train_%": X_tr["Location"].map(climate).value_counts(normalize=True) * 100,
                        "test_%": X_te["Location"].map(climate).value_counts(normalize=True) * 100})
    print("\nClimate-group mix (train vs test):\n", mix.round(1).to_string())

    folds = date_folds(X_tr["Date"], n_splits=4 if fast else 5)
    for i, (tr, va) in enumerate(folds):
        print(f"fold {i}: train {len(tr):>6,} rows to {X_tr['Date'].iloc[tr].max().date()} | "
              f"validate {len(va):>6,} rows {X_tr['Date'].iloc[va].min().date()}..{X_tr['Date'].iloc[va].max().date()}")

    # 2. baselines and variants
    print("\nCross-validation (training period only):")
    rows = [cv_rule(lambda X_: np.zeros(len(X_)), "Baseline: always 'No'", X_tr, y_tr, folds),
            cv_rule(lambda X_: X_["RainToday"].eq("Yes").astype(float), "Baseline: rain tomorrow = rain today",
                    X_tr, y_tr, folds)]
    variants = build_variants(100 if fast else 200)
    rows += [cv_model(model, name, X_tr, y_tr, folds) for name, model in variants.items()]

    # 3. tune the best forest set-up
    best_setup = max((r for r in rows if r["model"][:2] in ("A:", "B:", "C:")), key=lambda r: r["cv_pr_auc"])["model"]
    print(f"\nBest RF set-up on CV PR-AUC: {best_setup} -> tuning it")
    best_params = tune(variants[best_setup], X_tr, y_tr, folds, fast)
    tuned = clone(variants[best_setup]).set_params(**best_params)
    rows.append(cv_model(tuned, "D: tuned RF", X_tr, y_tr, folds))

    comp = pd.DataFrame(rows).set_index("model")
    comp.to_csv(out_dir / "classification_cv_comparison.csv")
    plots.cv_comparison(comp, y_tr.mean(), out_dir)
    trees_curve, lc = diagnostics(tuned, X_tr, y_tr, folds)

    # 4. threshold from out-of-fold predictions
    p_oof = oof_proba(tuned, X_tr, y_tr, folds)
    has = ~np.isnan(p_oof)
    thr = best_f1_threshold(y_tr[has], p_oof[has])
    oof_metrics = classification_metrics(y_tr[has], p_oof[has], thr)
    print(f"\nThreshold chosen on out-of-fold predictions: {thr:.3f} (OOF F1 {oof_metrics['f1']:.3f})")

    # 5. final fit, single test evaluation
    has_smote = "smote" in tuned.named_steps
    final = clone(tuned).set_params(clf__oob_score=not has_smote).fit(X_tr, y_tr)
    oob = getattr(final.named_steps["clf"], "oob_score_", None)
    p_te = final.predict_proba(X_te)[:, 1]
    test = classification_metrics(y_te, p_te, thr)

    logreg = clone(variants[LOGREG]).fit(X_tr, y_tr)
    p_lr = logreg.predict_proba(X_te)[:, 1]
    lr_thr = best_f1_threshold(y_tr[has], oof_proba(variants[LOGREG], X_tr, y_tr, folds)[has])
    lr_test = classification_metrics(y_te, p_lr, lr_thr)
    test_table = pd.DataFrame({
        "always 'No'": classification_metrics(y_te, np.zeros(len(y_te)), 0.5),
        "rain today": classification_metrics(y_te, X_te["RainToday"].eq("Yes").astype(float).values, 0.5),
        "logistic regression": lr_test,
        "RF @0.5": classification_metrics(y_te, p_te, 0.5),
        "RF @tuned threshold": test})
    print("\nTest set (scored once):\n", test_table.round(3).to_string())
    plots.test_results(y_te, p_te, p_lr, test, lr_test, thr, y_tr[has], p_oof[has], out_dir)

    # bias analysis
    by_climate = metrics_by_group(y_te, p_te, X_te["Location"].map(climate).rename("climate"), thr)
    by_season = metrics_by_group(y_te, p_te, X_te["Date"].dt.month.map(config.SEASON).rename("season"), thr)
    by_station = metrics_by_group(y_te, p_te, X_te["Location"], thr)
    weak = by_station[by_station["recall"] < test["recall"] - 0.15].sort_values("recall")
    print("\nTest metrics by climate group:\n", by_climate.round(3).to_string())
    print("\nTest metrics by season:\n", by_season.round(3).to_string())
    print(f"\nStations with recall > 15 points below overall ({test['recall']:.2f}):\n",
          weak.round(3).to_string() if len(weak) else "  none")
    plots.bias_by_station(by_station, test["recall"], out_dir)

    # interpretation
    sub = np.random.RandomState(config.SEED).choice(len(X_te), size=min(10_000, len(X_te)), replace=False)
    pi = permutation_importance(final, X_te.iloc[sub], y_te.iloc[sub], scoring="average_precision",
                                n_repeats=5, random_state=config.SEED, n_jobs=1)
    perm = pd.Series(pi.importances_mean, index=X_te.columns).drop("Date")
    impurity = pd.Series(final.named_steps["clf"].feature_importances_,
                         index=final.named_steps["pre"].get_feature_names_out())
    plots.classification_importance(perm, impurity, out_dir)

    def records(df):
        return df.round(4).reset_index().to_dict(orient="records")

    metrics = {
        "split": split_info, "cv_folds": len(folds), "best_setup": best_setup, "best_params": best_params,
        "threshold_from_oof": thr, "oof_metrics": oof_metrics, "oob_score": oob,
        "cv_comparison": records(comp), "trees_curve": trees_curve,
        "learning_curve": lc.round(4).to_dict(orient="records"), "test": test_table.round(4).to_dict(),
        "test_by_climate": records(by_climate), "test_by_season": records(by_season),
        "test_by_station": records(by_station), "weak_stations": records(weak),
        "permutation_importance": perm.sort_values(ascending=False).round(4).to_dict(),
        "runtime_s": round(time.time() - t0),
    }
    (out_dir / "classification_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(f"\nFigures and metrics written to {out_dir} ({time.time() - t0:.0f}s)")

    with tracking.tracking(track, "random-forest-classification", "D: tuned RF"):
        tracking.log_params({"setup": best_setup, "threshold": round(thr, 4), **best_params})
        tracking.log_metrics({f"test_{k}": v for k, v in test.items()})
        tracking.log_metrics({f"oof_{k}": v for k, v in oof_metrics.items()})
        tracking.log_artifacts(out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="fewer trees / folds / search iterations (quick check)")
    ap.add_argument("--track", action="store_true", help="log the run to MLflow (DagsHub if configured)")
    ap.add_argument("--out", type=Path, default=config.OUTPUT_DIR, help="output folder (default: outputs/)")
    args = ap.parse_args()
    main(args.fast, args.track, args.out)
