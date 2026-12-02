"""Generic EDA: structure, descriptive statistics, outliers, class balance, relationships with
the target and per-group target rates. Returns a Markdown report; figures go through `plots`."""

import pandas as pd

from . import plots


def _md(df, fmt=".2f"):
    return df.to_markdown(floatfmt=fmt)


def profile(df: pd.DataFrame, y: pd.Series, name: str, out_dir, notes=(), group_cols=()) -> str:
    """`df` = raw features (no target), `y` = 0/1 target aligned with df."""
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() >= 10]
    cat = [c for c in df.columns if c not in num]
    out = [f"# {name}: exploratory data analysis\n",
           f"\n## Structure\n- {len(df):,} rows × {df.shape[1]} features; {len(num)} numeric, {len(cat)} categorical / low-cardinality.\n",
           f"- Missing values: {int(df.isna().sum().sum())}; duplicate rows: {int(df.duplicated().sum())}.\n"]

    desc = pd.DataFrame({"mean": df[num].mean(), "median": df[num].median(), "mode": df[num].mode().iloc[0],
                         "std": df[num].std(), "min": df[num].min(), "max": df[num].max(),
                         "skew": df[num].skew()})
    q1, q3 = df[num].quantile(.25), df[num].quantile(.75)
    desc["outliers_%"] = (((df[num] < q1 - 1.5 * (q3 - q1)) | (df[num] > q3 + 1.5 * (q3 - q1))).mean() * 100)
    skewed = desc.index[desc["skew"].abs() > 1].tolist()
    out += ["\n## Numeric columns\n", _md(desc), "\n\n",
            f"- Strongly skewed (|skew| > 1): {', '.join(skewed) or 'none'}. Outliers are counted, not removed.\n"]

    rate = y.mean()
    out += ["\n## Target and class balance\n",
            f"- Positive class: **{rate:.1%}** ({int(y.sum()):,} of {len(y):,}), imbalance about 1 : {(1 - rate) / rate:.1f}.\n",
            f"- Always predicting the majority class gives {max(rate, 1 - rate):.1%} accuracy, so the main "
            "metric is **PR-AUC**, with ROC-AUC, recall and F1.\n"]

    corr = df[num].corrwith(y, method="spearman").sort_values(key=abs, ascending=False)
    out += ["\n## Relationship with the target\n", "Spearman correlation of numeric columns with the target:\n\n",
            _md(corr.head(8).to_frame("spearman")), "\n"]

    rows = []
    for c in group_cols:
        g = df[c] if c not in num else pd.qcut(df[c], 4, duplicates="drop", precision=0).astype(str)
        r = y.groupby(g, observed=True).agg(["mean", "size"])
        rows += [{"column": c, "group": str(k), "rows": int(v["size"]), "positive_rate_%": v["mean"] * 100}
                 for k, v in r.iterrows()]
    if rows:
        groups = pd.DataFrame(rows)
        out += ["\n## Target rate by group (bias check)\n", groups.to_markdown(index=False, floatfmt=".1f"), "\n"]

    if notes:
        out += ["\n## Notes that shape the model\n"] + [f"- {n}\n" for n in notes]

    slug = name.lower().split()[0]
    plots.distributions(df, num, y, out_dir, f"eda_{slug}_distributions.png", name)
    out.insert(3, f"\n![](eda_{slug}_distributions.png)\n")
    return "".join(out)
