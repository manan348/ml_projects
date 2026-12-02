"""Paths, seed and column definitions."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
SEED = 42
TEST_SIZE = 0.2

# ---- bank marketing (UCI) ---------------------------------------------------------------
BANK_CSV = DATA_DIR / "bank-full.csv"
BANK_TARGET = "y"
BANK_CAT = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]
# `duration` is the length of the sales call: it is only known after the call, when the
# outcome is already decided, so it leaks the target (the UCI documentation says the same).
BANK_LEAK = ["duration"]
BANK_NUM = ["age", "balance_log", "day", "campaign_log", "previous_log", "contacted_before", "days_since_contact"]

# ---- credit-card default (UCI, Taiwan 2005) ---------------------------------------------
CREDIT_CSV = DATA_DIR / "credit_card_default.csv"
CREDIT_TARGET = "default"
CREDIT_CAT = ["SEX", "EDUCATION", "MARRIAGE"]
PAY_STATUS = [f"PAY_{i}" for i in (0, 2, 3, 4, 5, 6)]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAID = [f"PAY_AMT{i}" for i in range(1, 7)]
CREDIT_NUM = (["LIMIT_BAL_log", "AGE"] + PAY_STATUS + [f"{c}_log" for c in BILL] + [f"{c}_log" for c in PAID]
              + ["utilisation", "months_late"])
