"""Credit-card default: will the client default next month? Linear vs RBF SVM.

  1. stratified 80/20 split (ID dropped, undocumented codes merged);
  2. tune a linear SVM on the full training set and an RBF SVM on a training sample;
  3. refit, score the test set once, compare with logistic regression;
  4. fairness check: precision / recall by sex, education and age group.

Run:  python train_credit.py [--sample N] [--out DIR]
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

    X, y = data.xy(data.load_credit(), config.CREDIT_TARGET)
    X_tr, X_te, y_tr, y_te = data.split(X, y)
    X_s, y_s = data.tuning_sample(X_tr, y_tr, sample)
    print(f"Train {len(X_tr):,} / test {len(X_te):,} | tuning sample {len(X_s):,} | default rate {y.mean():.3f}")

    results, test_scores, best_params = {}, {}, {}
    _, s, m = fit_and_score("Logistic regression", make_pipeline("credit", logistic()), X_tr, y_tr, X_te, y_te)
    results["Logistic regression"], test_scores["Logistic regression"] = m, s

    for kernel, (Xt, yt) in {"linear": (X_tr, y_tr), "rbf": (X_s, y_s)}.items():
        print(f"\n[{kernel}] tuning on {len(Xt):,} training rows")
        gs = tune(make_pipeline("credit", svm(kernel)), GRIDS[kernel], Xt, yt)
        best_params[kernel] = gs.best_params_
        name = f"SVM ({kernel})"
        _, s, m = fit_and_score(name, gs.best_estimator_, X_tr, y_tr, X_te, y_te)
        results[name], test_scores[name] = {**m, "cv_pr_auc": gs.best_score_}, s

    table = pd.DataFrame(results).T
    print("\nTest set (scored once):\n", table.round(3).to_string())
    best = table.drop(index="Logistic regression")["pr_auc"].idxmax()

    groups = {
        "sex": X_te["SEX"].map({1: "male", 2: "female"}).rename("sex"),
        "education": X_te["EDUCATION"].map({1: "graduate", 2: "university", 3: "high school", 4: "other"})
                                      .rename("education"),
        "age": pd.cut(X_te["AGE"], [0, 30, 40, 50, 100], labels=["<30", "30-39", "40-49", "50+"]).rename("age"),
    }
    fairness = {k: metrics_by_group(y_te, test_scores[best], g) for k, g in groups.items()}
    for k, t in fairness.items():
        print(f"\n{best}: test metrics by {k}\n", t.round(3).to_string())

    plots.model_comparison(table, y_te.mean(), out_dir, "credit_model_comparison.png",
                           "Credit default: SVM vs logistic regression")
    plots.group_metrics(fairness, out_dir, "credit_fairness.png", f"Credit default, {best}: test recall / precision by group")

    metrics = {"rows": {"train": len(X_tr), "test": len(X_te), "tuning_sample_rbf": len(X_s)},
               "best_params": best_params, "test": table.round(4).to_dict(orient="index"), "best_model": best,
               "fairness": {k: t.round(4).reset_index().to_dict(orient="records") for k, t in fairness.items()},
               "runtime_s": round(time.time() - t0)}
    (out_dir / "credit_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(f"\nWritten to {out_dir} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=int, default=10_000, help="training rows used for the RBF grid search")
    ap.add_argument("--out", type=Path, default=config.OUTPUT_DIR)
    args = ap.parse_args()
    main(args.sample, args.out)
