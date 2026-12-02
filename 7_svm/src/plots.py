"""Figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

BLUE, GREY, RED = "#3b82f6", "#9aa5b1", "crimson"


def set_style():
    sns.set_theme(style="whitegrid")


def save(fig, out_dir, name, dpi=120):
    fig.tight_layout()
    fig.savefig(Path(out_dir) / name, dpi=dpi)
    plt.close(fig)


def distributions(df, num, y, out_dir, name, title):
    """Histogram of each numeric column split by class (clipped at the 1st/99th percentile for display)."""
    n = len(num)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))
    for ax, c in zip(np.atleast_1d(axes).flat, num):
        lo, hi = df[c].quantile([.01, .99])
        d = pd.DataFrame({c: df[c].clip(lo, hi), "target": y.map({0: "no", 1: "yes"}).values})
        sns.histplot(d, x=c, hue="target", stat="density", common_norm=False, bins=40, element="step", ax=ax)
        ax.set_title(f"{c} (skew {df[c].skew():.1f})", fontsize=9)
        ax.set_xlabel("")
    for ax in np.atleast_1d(axes).flat[n:]:
        ax.axis("off")
    fig.suptitle(f"{title}: numeric distributions by class")
    save(fig, out_dir, name, dpi=110)


def model_comparison(table: pd.DataFrame, chance: float, out_dir, name, title):
    """Bar chart of test PR-AUC per model."""
    t = table.sort_values("pr_auc")
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(t) + 1.5))
    ax.barh(t.index, t["pr_auc"], color=[BLUE if i.startswith("SVM") else GREY for i in t.index])
    for i, v in enumerate(t["pr_auc"]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
    ax.axvline(chance, color=RED, ls="--", lw=1, label=f"chance ({chance:.2f})")
    ax.set(title=title, xlabel="test PR-AUC (average precision)", xlim=(0, max(t["pr_auc"]) * 1.15))
    ax.legend(loc="lower right")
    save(fig, out_dir, name)


def pr_curves(y, score_map: dict, out_dir, name, title):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for label, s in score_map.items():
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, label=label)
    ax.axhline(np.mean(y), color=RED, ls="--", lw=1, label="chance")
    ax.set(title=title, xlabel="recall", ylabel="precision")
    ax.legend(fontsize=8)
    save(fig, out_dir, name)


def group_metrics(tables: dict, out_dir, name, title):
    """Recall and precision per group, one panel per grouping column."""
    fig, axes = plt.subplots(1, len(tables), figsize=(5 * len(tables), 4), sharey=True)
    for ax, (col, t) in zip(np.atleast_1d(axes), tables.items()):
        x = np.arange(len(t))
        ax.bar(x - 0.2, t["recall"], 0.4, label="recall", color=BLUE)
        ax.bar(x + 0.2, t["precision"], 0.4, label="precision", color=GREY)
        ax.set_xticks(x, [str(i) for i in t.index], rotation=30)
        ax.set_title(col)
    np.atleast_1d(axes)[0].legend()
    fig.suptitle(title)
    save(fig, out_dir, name)
