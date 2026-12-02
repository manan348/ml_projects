"""EDA for both datasets -> outputs/eda_bank.md, outputs/eda_credit.md (+ one figure each).

Run:  python run_eda.py [--out DIR]
"""

import argparse
from pathlib import Path

from src import config, data, eda, plots


def bank_report(out_dir):
    df = data.load_bank()
    X, y = data.xy(df, config.BANK_TARGET)
    first = y.iloc[:20000]
    notes = [
        f"`duration` (call length) is only known after the call; its correlation with the target is "
        f"{X['duration'].corr(y, method='spearman'):.2f}, the strongest of all columns. It is removed to keep "
        "the model usable before a call.",
        f"Rows are in date order (May 2008 to Nov 2010). The notebooks used only the first 20,000 rows: success rate "
        f"{first.mean():.1%} vs {y.mean():.1%} overall, months {', '.join(df['month'].iloc[:20000].unique())} only, "
        f"and {(X['pdays'].iloc[:20000] != -1).sum()} previously contacted clients (vs {(X['pdays'] != -1).sum():,} "
        "overall). All rows are used here.",
        "`pdays = -1` means 'never contacted'; it becomes a flag plus a clean day count instead of a fake number.",
        "`balance`, `campaign` and `previous` are heavily skewed; SVM distances need a log transform and scaling.",
    ]
    return eda.profile(X, y, "Bank marketing", out_dir, notes, group_cols=["age", "marital", "contact", "poutcome"])


def credit_report(out_dir):
    raw = data.load_credit()
    X, y = data.xy(raw, config.CREDIT_TARGET)
    notes = [
        "EDUCATION codes 0, 5, 6 and MARRIAGE code 0 are undocumented; they are merged into 'other'.",
        "`ID` is a row number, not a feature (the notebook trained on it).",
        "PAY_x is the repayment status (-2/-1/0 = paid on time, 1-8 = months late): the strongest predictors.",
        "Bill and payment amounts are heavily skewed (and bills can be negative), so they get a signed log transform.",
        "SEX, EDUCATION and AGE are protected or sensitive attributes: test metrics are checked per group.",
    ]
    return eda.profile(X, y, "Credit default", out_dir, notes, group_cols=["SEX", "EDUCATION", "AGE"])


def main(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    plots.set_style()
    (out_dir / "eda_bank.md").write_text(bank_report(out_dir), encoding="utf-8")
    (out_dir / "eda_credit.md").write_text(credit_report(out_dir), encoding="utf-8")
    print(f"EDA reports written to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=config.OUTPUT_DIR)
    main(ap.parse_args().out)
