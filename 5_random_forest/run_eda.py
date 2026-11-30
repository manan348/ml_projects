"""Exploratory data analysis of weatherAUS (no model is trained).

Writes outputs/eda_summary.md, outputs/eda_numeric_stats.csv and 4 figures.

Run:  python run_eda.py [--out DIR]
"""

import argparse
from pathlib import Path

from src import config, data, eda


def main(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    report = eda.build_report(data.load_weather(), out_dir)
    (out_dir / "eda_summary.md").write_text(report, encoding="utf-8")
    print(f"EDA figures and summary written to {out_dir} (read eda_summary.md)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=config.OUTPUT_DIR, help="output folder (default: outputs/)")
    main(ap.parse_args().out)
