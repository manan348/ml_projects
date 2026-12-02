"""Bank marketing: will the client subscribe a term deposit? Compares SVM kernels.

  1. stratified 80/20 split of all 45k calls (`duration` removed: it leaks the outcome);
  2. for each kernel, grid search on a stratified sample of the TRAINING set (kernel SVMs
     scale roughly quadratically with rows), scored on PR-AUC;
  3. refit each kernel's best setting on the full training set, score the test set once;
  4. compare with logistic regression and check results per age group.

Run:  python train_bank.py [--sample N] [--out DIR]
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from src import config, data, plots
from src.evaluation import fit_and_score, metrics_by_group, tune
from src.pipelines import GRIDS, logistic, make_pipeline, svm


def main(sample: int, out_dir: Path):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    plots.set_style()

    X, y = data.xy(data.load_bank(), config.BANK_TARGET)
    X_tr, X_te, y_tr, y_te = data.split(X, y)
    X_s, y_s = data.tuning_sample(X_tr, y_tr, sample)
    print(f"Train {len(X_tr):,} / test {len(X_te):,} | tuning sample {len(X_s):,} | positive rate {y.mean():.3f}")

    results, test_scores, best_params = {}, {}, {}
    _, s, m = fit_and_score("Logistic regression", make_pipeline("bank", logistic()), X_tr, y_tr, X_te, y_te)
    results["Logistic regression"], test_scores["Logistic regression"] = m, s

    for kernel in ["linear", "rbf", "poly", "sigmoid"]:
        print(f"\n[{kernel}] tuning on the training sample")
        gs = tune(make_pipeline("bank", svm(kernel)), GRIDS[kernel], X_s, y_s)
        best_params[kernel] = gs.best_params_
        name = f"SVM ({kernel})"
        model, s, m = fit_and_score(name, gs.best_estimator_, X_tr, y_tr, X_te, y_te)
        results[name] = {**m, "cv_pr_auc_sample": gs.best_score_}
        test_scores[name] = s

    table = pd.DataFrame(results).T
    print("\nTest set (scored once):\n", table.round(3).to_string())
    best = table.drop(index="Logistic regression")["pr_auc"].idxmax()

    age_band = pd.cut(X_te["age"], [0, 30, 45, 60, 120], labels=["<30", "30-44", "45-59", "60+"]).rename("age")
    by_age = metrics_by_group(y_te, test_scores[best], age_band)
    print(f"\n{best}: test metrics by age group\n", by_age.round(3).to_string())

    plots.model_comparison(table, y_te.mean(), out_dir, "bank_model_comparison.png",
                           "Bank marketing: SVM kernels vs logistic regression")
    plots.pr_curves(y_te, test_scores, out_dir, "bank_pr_curves.png", "Bank marketing: precision-recall (test)")

    metrics = {"rows": {"train": len(X_tr), "test": len(X_te), "tuning_sample": len(X_s)},
               "best_params": best_params, "test": table.round(4).to_dict(orient="index"), "best_model": best,
               "test_by_age": by_age.round(4).reset_index().to_dict(orient="records"),
               "runtime_s": round(time.time() - t0)}
    (out_dir / "bank_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(f"\nWritten to {out_dir} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=int, default=10_000, help="training rows used for the grid search")
    ap.add_argument("--out", type=Path, default=config.OUTPUT_DIR)
    args = ap.parse_args()
    main(args.sample, args.out)
