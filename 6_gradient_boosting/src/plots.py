"""Figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

BLUE, GREY, RED = "#3b82f6", "#9aa5b1", "crimson"


def set_style():
    sns.set_theme(style="whitegrid")


def save(fig, out_dir, name, dpi=120):
    fig.tight_layout()
    fig.savefig(Path(out_dir) / name, dpi=dpi)
    plt.close(fig)


def distributions(df, num, y, out_dir, name, title):
    cols = 4
    rows = int(np.ceil(len(num) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))
    classification = y.nunique() == 2
    for ax, c in zip(np.atleast_1d(axes).flat, num):
        lo, hi = df[c].quantile([.005, .995])
        if classification:
            d = pd.DataFrame({c: df[c].clip(lo, hi).values, "target": y.map({0: "no", 1: "yes"}).values})
            sns.histplot(d, x=c, hue="target", stat="density", common_norm=False, bins=40, element="step", ax=ax)
        else:
            sns.histplot(df[c].clip(lo, hi), bins=40, ax=ax, color=BLUE)
        ax.set_title(f"{c} (skew {df[c].skew():.1f})", fontsize=9)
        ax.set_xlabel("")
    for ax in np.atleast_1d(axes).flat[len(num):]:
        ax.axis("off")
    fig.suptitle(f"{title}: numeric distributions" + (" by class" if classification else ""))
    save(fig, out_dir, name, dpi=110)


def movielens(ratings, per_user, per_movie, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ratings["rating"].value_counts().sort_index().plot.bar(ax=axes[0], color=BLUE)
    axes[0].set(title="Rating distribution", xlabel="rating")
    axes[1].hist(per_user, bins=np.logspace(np.log10(per_user.min()), np.log10(per_user.max()), 40), color=BLUE)
    axes[1].set(xscale="log", title="Ratings per user", xlabel="ratings (log scale)")
    s = per_movie.sort_values(ascending=False).to_numpy()
    axes[2].plot(np.arange(1, len(s) + 1), s, color=BLUE)
    axes[2].set(yscale="log", title="Ratings per movie (popularity long tail)", xlabel="movie rank")
    save(fig, out_dir, "eda_movielens.png", dpi=110)


def bar_comparison(values: pd.Series, out_dir, name, title, xlabel, highlight=(), lower_is_better=False, ref=None):
    v = values.sort_values(ascending=not lower_is_better)
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(v) + 1.5))
    ax.barh(v.index, v.values, color=[BLUE if any(h in i for h in highlight) else GREY for i in v.index])
    for i, x in enumerate(v.values):
        ax.text(x, i, f" {x:.3f}" if abs(x) < 100 else f" {x:,.0f}", va="center", fontsize=9)
    if ref is not None:
        ax.axvline(ref[1], color=RED, ls="--", lw=1, label=ref[0])
        ax.legend(loc="lower right")
    lo = v.min() * 0.9 if not lower_is_better else 0
    ax.set(title=title, xlabel=xlabel, xlim=(lo, v.max() * 1.08))
    save(fig, out_dir, name)


def roc_curves(y, prob_map: dict, out_dir, name, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, p in prob_map.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=label)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(title=title, xlabel="false positive rate", ylabel="true positive rate")
    ax.legend(fontsize=8)
    save(fig, out_dir, name)


def importance(imp: pd.Series, out_dir, name, title, xlabel):
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(imp) + 1.5))
    imp.sort_values().plot.barh(ax=ax, color=BLUE)
    ax.set(title=title, xlabel=xlabel)
    save(fig, out_dir, name)


def actual_vs_predicted(y, pred, r2, out_dir, name, title):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y, pred, s=3, alpha=0.2)
    lim = [min(y.min(), pred.min()), max(y.max(), pred.max())]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set(title=f"{title}  R²={r2:.3f}", xlabel="actual", ylabel="predicted")
    save(fig, out_dir, name)
