"""Exploratory data analysis of weatherAUS (target: RainTomorrow).

Each function analyses one aspect of the data and returns a Markdown section; the
figures it needs are drawn through `plots`. `build_report` puts the sections together.
Every modelling decision in the classifier points back to a finding here.
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from . import config, plots

TARGET, CAT = config.WEATHER_TARGET, config.WEATHER_CAT
STRUCTURAL = ["Sunshine", "Evaporation", "Cloud9am", "Cloud3pm", "Pressure9am", "WindGustSpeed"]


def _section(title, *parts) -> str:
    return f"\n## {title}\n" + "".join(parts)


def _md(df: pd.DataFrame, floatfmt=".2f") -> str:
    return df.to_markdown(floatfmt=floatfmt)


def numeric_columns(df):
    return [c for c in df.columns if df[c].dtype.kind == "f"]


def _labelled(df):
    lab = df.dropna(subset=[TARGET])
    return lab, lab[TARGET].eq("Yes")


def _missing_by_location(df):
    return df.groupby("Location")[numeric_columns(df)].apply(lambda g: g.isna().mean() * 100)


# ---- 1. structure ---------------------------------------------------------------------------
def structure(df) -> str:
    num = numeric_columns(df)
    per_loc = df["Location"].value_counts()
    per_year = df["Date"].dt.year.value_counts().sort_index()
    first = df.head(10000)["Location"]
    return _section(
        "1. Structure",
        f"- **{len(df):,} rows × {df.shape[1]} columns**: {len(num)} numeric, "
        f"{df.shape[1] - len(num) - 1} categorical, plus `Date`.\n",
        f"- Dates {df['Date'].min():%Y-%m-%d} to {df['Date'].max():%Y-%m-%d}; "
        f"**{df['Location'].nunique()} locations**, {per_loc.min():,}–{per_loc.max():,} rows each.\n",
        f"- Duplicate rows: {df.duplicated().sum()}; duplicate (Location, Date): "
        f"{df.duplicated(['Location', 'Date']).sum()}.\n",
        f"- Rows per year: {', '.join(f'{k}: {v:,}' for k, v in per_year.items())}. "
        "2007–2008 are sparse (stations joined gradually) and 2017 is a half year.\n",
        f"- The original notebook used `df.head(10000)`: only {first.nunique()} locations "
        f"({', '.join(first.unique())}), so it was not representative.\n")


# ---- 2. data quality ------------------------------------------------------------------------
def data_quality(df) -> str:
    rows = []
    for c, (lo, hi) in config.WEATHER_RANGES.items():
        s = df[c].dropna()
        rows.append({"column": c, "min": s.min(), "max": s.max(),
                     "below_range": int((s < lo).sum()), "above_range": int((s > hi).sum())})
    quality = pd.DataFrame(rows).set_index("column")
    cloud9 = int(((df["Cloud9am"] == 9) | (df["Cloud3pm"] == 9)).sum())

    known = df.dropna(subset=["Rainfall", "RainToday"])
    rt_agree = ((known["Rainfall"] > 1) == (known["RainToday"] == "Yes")).mean()
    nxt = df.sort_values(["Location", "Date"]).copy()
    nxt["next_date"] = nxt.groupby("Location")["Date"].shift(-1)
    nxt["next_raintoday"] = nxt.groupby("Location")["RainToday"].shift(-1)
    consec = nxt[nxt["next_date"] - nxt["Date"] == pd.Timedelta(days=1)].dropna(subset=[TARGET, "next_raintoday"])
    label_agree = (consec[TARGET] == consec["next_raintoday"]).mean()
    return _section(
        "2. Data quality",
        "Values outside plausible physical ranges (flagged, not altered):\n\n", _md(quality, ".1f"), "\n\n",
        f"- Cloud = 9 oktas (sky obscured) appears in {cloud9:,} rows: valid code, kept.\n",
        f"- `RainToday == (Rainfall > 1 mm)` holds for **{rt_agree:.2%}** of rows.\n",
        f"- `RainTomorrow` equals the next day's `RainToday` at the same station for "
        f"**{label_agree:.2%}** of consecutive days, so the label really is tomorrow's rain. "
        "Tomorrow's `Rainfall` must never be a feature.\n")


# ---- 3. descriptive statistics ----------------------------------------------------------------
def descriptive_stats(df, out_dir) -> str:
    d = df[numeric_columns(df)]
    desc = pd.DataFrame({
        "mean": d.mean(), "median": d.median(), "mode": d.mode().iloc[0], "std": d.std(),
        "min": d.min(), "q1": d.quantile(.25), "q3": d.quantile(.75), "max": d.max(),
        "iqr": d.quantile(.75) - d.quantile(.25), "skew": d.skew(), "kurtosis": d.kurt(),
    })
    desc["mean_minus_median"] = desc["mean"] - desc["median"]
    desc.to_csv(out_dir / "eda_numeric_stats.csv")
    cols = CAT + [TARGET]
    cat_desc = pd.DataFrame({
        "unique": df[cols].nunique(),
        "mode": df[cols].mode().iloc[0],
        "mode_share_%": [df[c].value_counts(normalize=True).iloc[0] * 100 for c in cols],
        "missing_%": df[cols].isna().mean() * 100,
    })
    skewed = desc.index[desc["skew"].abs() > 1].tolist()
    return _section(
        "3. Descriptive statistics",
        "Numeric columns (also saved as `eda_numeric_stats.csv`):\n\n", _md(desc.drop(columns=["q1", "q3"])), "\n\n",
        f"- Strongly skewed (|skew| > 1): **{', '.join(skewed)}**. Rainfall has median "
        f"{desc.loc['Rainfall', 'median']:.1f} but mean {desc.loc['Rainfall', 'mean']:.2f}: most days are dry "
        "and a few are very wet. For skewed columns the median is the better 'typical' value, "
        "which is why missing values are imputed with the median.\n",
        "- Temperatures, humidity and pressure are close to symmetric (mean ≈ median).\n",
        "- Random forests split on thresholds, so skew and outliers do not need log transforms or "
        "capping; those only matter for distance- or gradient-based models.\n\n",
        "Categorical columns:\n\n", _md(cat_desc, ".1f"), "\n")


# ---- 4. distributions and outliers --------------------------------------------------------------
def distributions(df, out_dir) -> str:
    num = numeric_columns(df)
    plots.numeric_distributions(df, num, out_dir)
    iqr_out = {}
    for c in num:
        q1, q3 = df[c].quantile([.25, .75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        iqr_out[c] = ((df[c] < lo) | (df[c] > hi)).mean() * 100
    iqr_out = pd.Series(iqr_out).sort_values(ascending=False)
    return _section(
        "4. Distributions and outliers",
        "![](eda_numeric_distributions.png)\n\n",
        "Share of values outside the 1.5×IQR fences (counted, **not removed**):\n\n",
        _md(iqr_out.to_frame("outlier_%"), ".1f"), "\n\n",
        "- Rainfall 'outliers' are real heavy-rain days, the very signal we want; capping them "
        "(as the notebook did) throws information away.\n",
        "- Outliers are kept: tree splits are not pulled by extreme values.\n")


# ---- 5. missing values ----------------------------------------------------------------------
def missing_values(df, out_dir) -> str:
    num = numeric_columns(df)
    y = df[TARGET].map({"No": 0, "Yes": 1})
    miss = (df.isna().mean() * 100).sort_values(ascending=False)
    miss = miss[miss > 0]
    loc_miss = _missing_by_location(df)
    never = {c: int((loc_miss[c] == 100).sum()) for c in STRUCTURAL}
    plots.missing_by_location(loc_miss.loc[:, miss.index.intersection(num)], out_dir)

    rate_by_missing = pd.DataFrame({
        c: {"rain_rate_if_present_%": y[df[c].notna()].mean() * 100,
            "rain_rate_if_missing_%": y[df[c].isna()].mean() * 100}
        for c in STRUCTURAL}).T
    gap = (rate_by_missing["rain_rate_if_missing_%"] - rate_by_missing["rain_rate_if_present_%"]).abs()
    return _section(
        "5. Missing values",
        _md(miss.to_frame("missing_%"), ".1f"), "\n\n",
        "Locations where a column is **never** recorded: " + ", ".join(f"{k}: {v}" for k, v in never.items()) + ".\n\n",
        "![](eda_missing_by_location.png)\n\n",
        "Does missingness relate to the target?\n\n", _md(rate_by_missing, ".1f"), "\n\n",
        "- Missingness is **structural** (whole stations lack an instrument), not random. The rain rate "
        f"barely changes when a value is missing (largest gap: {gap.idxmax()}, {gap.max():.1f} points), "
        "so missingness itself is a weak signal. The model gets a median imputation **plus a "
        "missing-indicator flag** so it can tell imputed values from measured ones, and imputers are "
        "fitted on training data only.\n",
        "- KNN imputation over the whole dataset (as in the notebook) is avoided: it leaks test "
        "rows into training and is slow on 140k rows.\n")


# ---- 6. target and class imbalance ------------------------------------------------------------
def target_balance(df, out_dir) -> str:
    tgt = df[TARGET].value_counts(dropna=False)
    lab, yl = _labelled(df)
    by_month = yl.groupby(lab["Date"].dt.month).mean() * 100
    by_year = yl.groupby(lab["Date"].dt.year).mean() * 100
    plots.target_balance(tgt, by_month, by_year, out_dir)
    ratio = (~yl).sum() / yl.sum()
    return _section(
        "6. Target and class imbalance",
        f"- No {tgt.get('No', 0):,} ({tgt.get('No', 0) / len(df):.1%}), Yes {tgt.get('Yes', 0):,} "
        f"({tgt.get('Yes', 0) / len(df):.1%}), missing {df[TARGET].isna().sum():,} "
        f"({df[TARGET].isna().mean():.1%}).\n",
        f"- Among labelled rows: **{yl.mean():.1%} rain**, imbalance about **1 : {ratio:.1f}**.\n",
        f"- A model that always says 'No' scores {1 - yl.mean():.1%} accuracy, so accuracy is "
        "misleading. The main metric is **PR-AUC** (average precision), with ROC-AUC, F1, "
        "precision and recall alongside.\n",
        "- Rows with a missing label are **dropped**; the notebook filled them with the mode "
        "('No'), inventing labels.\n",
        f"- Rain rate by month ranges {by_month.min():.1f}%–{by_month.max():.1f}% (seasonality → "
        "month sin/cos features).\n\n",
        "![](eda_target_balance.png)\n")


# ---- 7. bias checks ---------------------------------------------------------------------------
def bias_checks(df) -> str:
    lab, yl = _labelled(df)
    by_loc = (yl.groupby(lab["Location"]).mean() * 100).sort_values()
    by_year = yl.groupby(lab["Date"].dt.year).mean() * 100
    per_loc = df["Location"].value_counts()
    never_sunshine = int((_missing_by_location(df)["Sunshine"] == 100).sum())
    tercile = pd.qcut(by_loc, 3, labels=["dry", "moderate", "wet"])
    miss_lab = df[TARGET].isna().groupby(df["Location"]).mean().sort_values(ascending=False) * 100
    return _section(
        "7. Bias checks",
        "**Geographic.** Rain rate ranges from "
        f"{by_loc.min():.1f}% ({by_loc.idxmin()}) to {by_loc.max():.1f}% ({by_loc.idxmax()}). "
        f"Station row counts range {per_loc.min():,}–{per_loc.max():,}, so no station dominates, "
        "but dry inland and wet coastal stations behave very differently. "
        "Stations are grouped into dry / moderate / wet terciles (by rain rate) so test performance "
        "can be checked per group: "
        + "; ".join(f"{g}: {', '.join(tercile[tercile == g].index[:5])}…" for g in ["dry", "moderate", "wet"])
        + "\n\n",
        "**Temporal / sampling.** Few rows before 2009 and a half year in 2017; rain rate by year "
        f"ranges {by_year.min():.1f}%–{by_year.max():.1f}%. Neighbouring days are correlated and one weather "
        "system hits many stations on the same date, so a random split leaks. **The split is by date**: "
        "train on the past, test on the most recent period.\n\n",
        f"**Measurement.** {never_sunshine} stations never record Sunshine. A model can learn "
        "'Sunshine missing → this kind of station' instead of weather. Missing-indicator flags make this "
        "explicit, and per-group test metrics show whether those stations are served worse.\n\n",
        f"**Label.** Missing labels per station: max {miss_lab.max():.1f}% ({miss_lab.idxmax()}), "
        f"median {miss_lab.median():.1f}%. They are dropped, not imputed.\n")


# ---- 8. relationships with the target ---------------------------------------------------------
def relationships(df, out_dir) -> str:
    num = numeric_columns(df)
    lab, yl = _labelled(df)
    numy = lab[num].assign(RainTomorrow=yl.astype(int))
    pear, spear = numy.corr(), numy.corr(method="spearman")
    plots.correlation(pear, spear, out_dir)
    pairs = (pear.drop(index=TARGET, columns=TARGET).where(np.triu(np.ones((len(num),) * 2, bool), 1))
             .stack().loc[lambda s: s.abs() > 0.8].sort_values(key=abs, ascending=False))
    rain_by_dir = yl.groupby(lab["WindGustDir"]).mean().mul(100).sort_values()
    ct = pd.crosstab(lab["RainToday"], lab[TARGET], normalize="index").mul(100)

    sample = lab.sample(30_000, random_state=0)
    Xmi = sample[num].fillna(sample[num].median())
    for c in CAT:
        Xmi[c] = sample[c].astype("category").cat.codes
    mi = pd.Series(mutual_info_classif(Xmi, sample[TARGET].eq("Yes"),
                                       discrete_features=[False] * len(num) + [True] * len(CAT), random_state=0),
                   index=Xmi.columns).sort_values(ascending=False)
    return _section(
        "8. Relationships with the target",
        "![](eda_correlation.png)\n\n",
        "Correlation with RainTomorrow (Spearman, top 8 by magnitude):\n\n",
        _md(spear[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).head(8).to_frame("spearman")), "\n\n",
        "Highly correlated feature pairs (|Pearson| > 0.8): "
        + ", ".join(f"{a}/{b} ({v:.2f})" for (a, b), v in pairs.items()) + ". "
        "Redundant for interpretation, harmless for a forest (it spreads importance between them).\n\n",
        "RainToday vs RainTomorrow (% of row):\n\n", _md(ct, ".1f"), "\n\n",
        f"Rain rate by WindGustDir: {rain_by_dir.idxmin()} {rain_by_dir.min():.1f}% to "
        f"{rain_by_dir.idxmax()} {rain_by_dir.max():.1f}%.\n\n",
        "Mutual information with the target (30k-row sample, top 10):\n\n",
        _md(mi.head(10).to_frame("mutual_info"), ".3f"), "\n")


# ---- 9. leakage review ----------------------------------------------------------------------
def leakage_review() -> str:
    return _section(
        "9. Leakage review",
        "Every feature is measured on or before today (9am / 3pm readings, today's rainfall, today's "
        "gust). Nothing describes tomorrow: `RISK_MM` (tomorrow's rainfall, the usual leak in this "
        "dataset) is **not** in this file. Leakage risks are therefore procedural, and handled in the "
        "modelling code:\n\n"
        "- split by date, never randomly;\n"
        "- imputation, encoding and SMOTE are fitted inside the pipeline on training folds only;\n"
        "- feature selection and the decision threshold are chosen on training data (out-of-fold), "
        "never on the test set.\n")


def build_report(df: pd.DataFrame, out_dir) -> str:
    """Run every analysis, draw the figures into `out_dir` and return the Markdown report."""
    plots.set_style()
    return "".join([
        "# weatherAUS: exploratory data analysis\n",
        "Generated by `run_eda.py`. Target: `RainTomorrow` (will it rain >1 mm tomorrow).\n",
        structure(df), data_quality(df), descriptive_stats(df, out_dir), distributions(df, out_dir),
        missing_values(df, out_dir), target_balance(df, out_dir), bias_checks(df),
        relationships(df, out_dir), leakage_review(),
    ])
