"""EDA reports (Markdown) for the three datasets; figures go through `plots`."""

import numpy as np
import pandas as pd

from . import plots


def _section(title, *parts):
    return f"\n## {title}\n" + "".join(parts)


def profile(df: pd.DataFrame, y: pd.Series, name: str, slug: str, out_dir, notes=(), group_cols=()) -> str:
    """Structure, descriptive statistics, outliers, target, correlations and per-group target rates."""
    classification = y.nunique() == 2
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() >= 10]
    desc = pd.DataFrame({"mean": df[num].mean(), "median": df[num].median(), "mode": df[num].mode().iloc[0],
                         "std": df[num].std(), "min": df[num].min(), "max": df[num].max(), "skew": df[num].skew()})
    q1, q3 = df[num].quantile(.25), df[num].quantile(.75)
    desc["outliers_%"] = ((df[num] < q1 - 1.5 * (q3 - q1)) | (df[num] > q3 + 1.5 * (q3 - q1))).mean() * 100

    if classification:
        rate = y.mean()
        target = (f"- Positive class **{rate:.1%}** ({int(y.sum()):,} of {len(y):,}): "
                  + ("balanced, so accuracy and ROC-AUC are both meaningful.\n" if 0.4 < rate < 0.6
                     else f"imbalanced (1 : {(1 - rate) / rate:.1f}).\n"))
    else:
        target = (f"- `{y.name}`: mean {y.mean():.2f}, median {y.median():.2f}, std {y.std():.2f}, "
                  f"range {y.min():.1f} to {y.max():.1f}, skew {y.skew():.2f}.\n")
    corr = df[num].corrwith(y, method="spearman").sort_values(key=abs, ascending=False)

    rows = []
    for c in group_cols:
        g = df[c] if df[c].nunique() < 10 else pd.qcut(df[c], 4, duplicates="drop", precision=0).astype(str)
        for k, v in y.groupby(g, observed=True).agg(["mean", "size"]).iterrows():
            rows.append({"column": c, "group": str(k), "rows": int(v["size"]),
                         ("positive_rate_%" if classification else "mean_target"): v["mean"] * (100 if classification else 1)})

    plots.distributions(df, num, y, out_dir, f"eda_{slug}_distributions.png", name)
    out = [f"# {name}: exploratory data analysis\n",
           _section("Structure", f"- {len(df):,} rows × {df.shape[1]} features ({len(num)} numeric).\n",
                    f"- Missing values: {int(df.isna().sum().sum())}; duplicate rows: {int(df.duplicated().sum())}.\n"),
           f"\n![](eda_{slug}_distributions.png)\n",
           _section("Numeric columns", desc.to_markdown(floatfmt=".2f"), "\n\n",
                    f"- Skewed (|skew| > 1): {', '.join(desc.index[desc['skew'].abs() > 1]) or 'none'}. "
                    "Outliers are counted, not removed: boosted trees split on thresholds, so extreme values "
                    "do not distort them.\n"),
           _section("Target", target),
           _section("Relationship with the target", "Spearman correlation with the target:\n\n",
                    corr.head(8).to_frame("spearman").to_markdown(floatfmt=".2f"), "\n")]
    if rows:
        out.append(_section("Target by group (bias check)",
                            pd.DataFrame(rows).to_markdown(index=False, floatfmt=".1f"), "\n"))
    if notes:
        out.append(_section("Notes that shape the model", *[f"- {n}\n" for n in notes]))
    return "".join(out)


def movielens_profile(ratings, users, movies, out_dir) -> str:
    per_user = ratings.groupby("userId").size()
    per_movie = ratings.groupby("movieId").size()
    density = len(ratings) / (ratings["userId"].nunique() * ratings["movieId"].nunique())
    dist = ratings["rating"].value_counts(normalize=True).sort_index() * 100
    share_top = tail_share(per_movie)
    plots.movielens(ratings, per_user, per_movie, out_dir)
    ts = pd.to_datetime(ratings["timestamp"], unit="s")
    return "".join([
        "# MovieLens 1M: exploratory data analysis\n",
        _section("Structure",
                 f"- {len(ratings):,} ratings from {ratings['userId'].nunique():,} users on "
                 f"{ratings['movieId'].nunique():,} movies ({len(movies):,} in the catalogue).\n",
                 f"- Matrix density {density:.1%}: most user-movie pairs are unrated.\n",
                 f"- Ratings from {ts.min():%Y-%m-%d} to {ts.max():%Y-%m-%d}; every user rated at least "
                 f"{per_user.min()} movies (median {int(per_user.median())}, max {per_user.max():,}).\n"),
         "\n![](eda_movielens.png)\n",
        _section("Ratings",
                 "Share of each rating (%):\n\n", dist.to_frame("share_%").to_markdown(floatfmt=".1f"), "\n\n",
                 f"- Mean {ratings['rating'].mean():.2f}, median {ratings['rating'].median():.0f}: users mostly "
                 "rate movies they liked. Relevance for ranking: 1-2 -> 0, 3 -> 1, 4 -> 2, 5 -> 3.\n"),
        _section("Popularity bias",
                 f"- The top 10 % of movies receive {share_top:.0%} of all ratings; "
                 f"{(per_movie < 5).sum():,} movies have fewer than 5 ratings.\n",
                 "- Averages of rarely rated movies are noisy, so movie means are shrunk towards the global "
                 "mean; a popularity baseline is included because it is hard to beat.\n"),
        _section("Notes that shape the model",
                 "- Split per user by time (oldest 70 % train, next 10 % validation, newest 20 % test): the model "
                 "predicts a user's future taste from their past.\n",
                 "- `rating` is the label, so it can never be a feature; user and movie statistics are computed "
                 "from training ratings only (leave-one-out for training rows).\n",
                 "- `zip` is dropped: it is close to personally identifying and adds noise.\n"),
    ])


def tail_share(counts: pd.Series, top=0.1) -> float:
    s = counts.sort_values(ascending=False)
    return float(s.head(int(np.ceil(len(s) * top))).sum() / s.sum())
