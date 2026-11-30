"""All figures. Each function draws one PNG into `out_dir`."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve  # noqa: E402

BLUE, GREY, RED = "#3b82f6", "#9aa5b1", "crimson"


def set_style():
    sns.set_theme(style="whitegrid")


def save(fig, out_dir: Path, name: str, dpi=120):
    fig.tight_layout()
    fig.savefig(Path(out_dir) / name, dpi=dpi)
    plt.close(fig)


# ---- EDA --------------------------------------------------------------------------------------
def numeric_distributions(df: pd.DataFrame, num, out_dir):
    fig, axes = plt.subplots(4, 4, figsize=(16, 13))
    for ax, c in zip(axes.flat, num):
        sns.histplot(df[c].dropna(), bins=50, kde=True, ax=ax, color=BLUE)
        ax.axvline(df[c].mean(), color=RED, lw=1.2, label="mean")
        ax.axvline(df[c].median(), color="black", ls="--", lw=1.2, label="median")
        ax.set_title(f"{c}  (skew {df[c].skew():.2f})", fontsize=10)
        ax.set_xlabel("")
    axes.flat[0].legend()
    fig.suptitle("Numeric distributions: mean vs median", fontsize=14)
    save(fig, out_dir, "eda_numeric_distributions.png", dpi=110)


def missing_by_location(loc_miss: pd.DataFrame, out_dir):
    fig, ax = plt.subplots(figsize=(13, 12))
    sns.heatmap(loc_miss, cmap="Reds", vmin=0, vmax=100, cbar_kws={"label": "% missing"}, ax=ax)
    ax.set_title("Missing values by location: gaps are per station, not random")
    save(fig, out_dir, "eda_missing_by_location.png", dpi=110)


def target_balance(counts: pd.Series, by_month: pd.Series, by_year: pd.Series, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    counts.plot.bar(ax=axes[0], color=[GREY, BLUE, "#f59e0b"])
    axes[0].set_title("RainTomorrow counts (incl. missing)")
    by_month.plot.bar(ax=axes[1], color=BLUE)
    axes[1].set(title="Rain rate by month (%)", xlabel="month")
    by_year.plot.bar(ax=axes[2], color=BLUE)
    axes[2].set(title="Rain rate by year (%)", xlabel="year")
    save(fig, out_dir, "eda_target_balance.png", dpi=110)


def correlation(pearson: pd.DataFrame, spearman: pd.DataFrame, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    for ax, m, t in [(axes[0], pearson, "Pearson"), (axes[1], spearman, "Spearman")]:
        sns.heatmap(m, cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax, annot=True, fmt=".1f",
                    annot_kws={"size": 7})
        ax.set_title(f"{t} correlation")
    save(fig, out_dir, "eda_correlation.png", dpi=110)


# ---- classification -----------------------------------------------------------------------------
def cv_comparison(comp: pd.DataFrame, chance: float, out_dir):
    plot = comp.dropna(subset=["cv_pr_auc"]).sort_values("cv_pr_auc")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = [BLUE if i.startswith(("A:", "A2:", "B:", "C:", "D:")) else GREY for i in plot.index]
    ax.barh(plot.index, plot["cv_pr_auc"], xerr=plot["cv_pr_auc_std"], color=colors)
    ax.axvline(chance, color=RED, ls="--", lw=1, label=f"chance (rain rate {chance:.2f})")
    ax.set(title="Date-based CV PR-AUC (higher is better)", xlabel="average precision")
    ax.legend(loc="lower right")
    save(fig, out_dir, "classification_variant_comparison.png")


def test_results(y_te, p_te, p_lr, test, lr_test, thr, y_oof, p_oof, out_dir):
    """ROC, PR, confusion matrix, probabilities by class, calibration and threshold choice."""
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    fpr, tpr, _ = roc_curve(y_te, p_te)
    fl, tl, _ = roc_curve(y_te, p_lr)
    axes[0, 0].plot(fpr, tpr, label=f"RF (AUC {test['roc_auc']:.3f})")
    axes[0, 0].plot(fl, tl, label=f"logistic (AUC {lr_test['roc_auc']:.3f})", alpha=.8)
    axes[0, 0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0, 0].set(title="ROC curve (test)", xlabel="false positive rate", ylabel="true positive rate")
    axes[0, 0].legend()

    pr, rc, _ = precision_recall_curve(y_te, p_te)
    pl, rl, _ = precision_recall_curve(y_te, p_lr)
    axes[0, 1].plot(rc, pr, label=f"RF (AP {test['pr_auc']:.3f})")
    axes[0, 1].plot(rl, pl, label=f"logistic (AP {lr_test['pr_auc']:.3f})", alpha=.8)
    axes[0, 1].axhline(np.mean(y_te), color=RED, ls="--", lw=1, label="chance")
    axes[0, 1].scatter([test["recall"]], [test["precision"]], color="black", zorder=3, label=f"threshold {thr:.2f}")
    axes[0, 1].set(title="Precision-recall curve (test)", xlabel="recall", ylabel="precision")
    axes[0, 1].legend()

    ConfusionMatrixDisplay.from_predictions(y_te, (p_te >= thr).astype(int), display_labels=["No rain", "Rain"],
                                            cmap="Blues", values_format=",", ax=axes[0, 2], colorbar=False)
    axes[0, 2].set_title(f"Confusion matrix (threshold {thr:.2f})")
    axes[0, 2].grid(False)

    sns.histplot(x=p_te, hue=pd.Series(y_te).map({0: "No rain", 1: "Rain"}).values, bins=40, stat="density",
                 common_norm=False, element="step", ax=axes[1, 0])
    axes[1, 0].axvline(thr, color="black", ls="--", lw=1)
    axes[1, 0].set(title="Predicted probability by true class", xlabel="P(rain tomorrow)")

    frac_pos, mean_pred = calibration_curve(y_te, p_te, n_bins=10, strategy="quantile")
    axes[1, 1].plot(mean_pred, frac_pos, "o-", label=f"RF (Brier {test['brier']:.3f})")
    axes[1, 1].plot([0, 1], [0, 1], "k--", lw=1, label="perfectly calibrated")
    axes[1, 1].set(title="Calibration (test)", xlabel="mean predicted probability", ylabel="observed rain rate")
    axes[1, 1].legend()

    prc, rcc, thc = precision_recall_curve(y_oof, p_oof)
    axes[1, 2].plot(thc, prc[:-1], label="precision")
    axes[1, 2].plot(thc, rcc[:-1], label="recall")
    axes[1, 2].axvline(thr, color="black", ls="--", lw=1, label=f"chosen {thr:.2f}")
    axes[1, 2].set(title="Threshold choice (out-of-fold, training period)", xlabel="threshold")
    axes[1, 2].legend()
    save(fig, out_dir, "classification_test_results.png")


def bias_by_station(by_station: pd.DataFrame, overall_recall: float, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(16, 11))
    s = by_station.sort_values("rain_rate")
    axes[0].barh(s.index, s["recall"], color=BLUE, label="recall")
    axes[0].barh(s.index, s["precision"], color="none", edgecolor="black", label="precision")
    axes[0].axvline(overall_recall, color=RED, ls="--", lw=1, label="overall recall")
    axes[0].set(title="Test recall / precision by station (driest at the bottom)", xlabel="score")
    axes[0].legend(loc="lower right")
    axes[1].scatter(s["rain_rate"], s["pr_auc"], color=BLUE)
    for loc, r in s.iterrows():
        axes[1].annotate(loc, (r["rain_rate"], r["pr_auc"]), fontsize=7, alpha=.7)
    axes[1].set(title="Station rain rate vs test PR-AUC", xlabel="rain rate in test period", ylabel="PR-AUC")
    save(fig, out_dir, "classification_bias_by_station.png")


def classification_importance(perm: pd.Series, impurity: pd.Series, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    perm.sort_values().plot.barh(ax=axes[0], color=BLUE)
    axes[0].set(title="Permutation importance on test (PR-AUC drop)", xlabel="drop in average precision")
    impurity.sort_values().tail(20).plot.barh(ax=axes[1], color=GREY)
    axes[1].set(title="Impurity importance (top 20, biased to high-cardinality features)", xlabel="importance")
    save(fig, out_dir, "classification_feature_importance.png")


# ---- regression -------------------------------------------------------------------------------
def regression_comparison(comp: pd.DataFrame, tree_rmse: float, out_dir):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(comp.index, comp["cv_rmse"], xerr=comp["cv_rmse_std"], color=[GREY, BLUE, "#10b981"])
    ax.axvline(tree_rmse, color=RED, ls="--", lw=1, label="single tree (test)")
    ax.invert_yaxis()
    ax.set(title="5-fold CV RMSE by variant (lower is better)", xlabel="RMSE (USD)")
    ax.legend(loc="lower right")
    save(fig, out_dir, "regression_variant_comparison.png")


def actual_vs_predicted(y_te, pred, r2: float, out_dir):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_te, pred, s=6, alpha=0.3)
    lim = [0, 520_000]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set(xlim=lim, ylim=lim, title=f"Actual vs predicted (test)  R²={r2:.3f}",
           xlabel="Actual (USD)", ylabel="Predicted (USD)")
    save(fig, out_dir, "regression_actual_vs_predicted.png")


def regression_importance(imp: pd.Series, out_dir):
    fig, ax = plt.subplots(figsize=(7, 4))
    imp.sort_values().plot.barh(ax=ax, color=BLUE)
    ax.set(title="Permutation importance (test): RMSE increase when shuffled", xlabel="USD")
    save(fig, out_dir, "regression_feature_importance.png")
