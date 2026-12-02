# Support Vector Machine Projects

Two leakage-free SVM projects, written as a modular Python package:

1. **Bank marketing** ([UCI](https://archive.ics.uci.edu/dataset/222/bank+marketing), 45k calls): will a client subscribe a term deposit? Compares linear, RBF, polynomial and sigmoid kernels.
2. **Credit-card default** ([UCI](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), 30k clients): will a client default next month? Linear vs RBF SVM, with a fairness check.

All scaling and encoding happen inside a pipeline fitted on training data only. Kernels are tuned on a 10,000-row sample of the training set (kernel SVMs slow down sharply with more rows), refit on the full training set and scored on the test set once.

## 1. Bank marketing

**Key EDA findings** ([`outputs/eda_bank.md`](outputs/eda_bank.md)):
- 11.7 % of calls succeed, so the main metric is **PR-AUC**.
- `duration` (call length) is only known after the call, so it leaks the outcome and is removed.
- The original notebooks used the first 20,000 rows only: May–Aug 2008, 4.6 % success, no previously contacted clients.

| Model (test set) | PR-AUC | ROC-AUC | F1 | Recall |
|---|---|---|---|---|
| Logistic regression | 0.412 | 0.772 | 0.379 | 0.642 |
| SVM linear | 0.408 | 0.772 | 0.382 | 0.649 |
| **SVM RBF** | **0.425** | **0.793** | 0.454 | 0.595 |
| SVM polynomial (degree 2) | 0.423 | 0.792 | **0.460** | 0.590 |
| SVM sigmoid | 0.375 | 0.753 | 0.373 | 0.609 |

- Non-linear kernels (RBF, polynomial) beat linear models, but only slightly; sigmoid is the weakest.
- Without the leaky `duration` column, about 0.42 PR-AUC is realistic (chance is 0.12).
- Clients aged 60+ subscribe far more often (43 %), and the model flags 91 % of them.

## 2. Credit-card default

| Model (test set) | PR-AUC | ROC-AUC | F1 | Recall |
|---|---|---|---|---|
| Logistic regression | **0.500** | 0.750 | 0.507 | 0.582 |
| SVM linear | 0.497 | 0.749 | 0.510 | 0.576 |
| SVM RBF | 0.494 | **0.763** | **0.531** | **0.589** |

- All three models are close: repayment history (`PAY_x`) carries most of the signal.
- **Fairness:** recall is similar for women (0.56) and men (0.60) and across age groups; the small "other" education group (82 test clients, 6 % default) gets no positive predictions.

## What was fixed from the original notebooks

- A second scaler was fitted on the test set; outlier capping and log transforms ran before the split.
- A bug assigned the scaled `campaign` values to `duration` and vice versa.
- `duration` (outcome leak) and `ID` (row number) were used as features.
- Only the first 20,000 bank rows were used; the three kernel notebooks were copies with one line changed.

## Project structure

```
7_svm/
├── run_eda.py          # EDA reports for both datasets
├── train_bank.py       # kernel comparison
├── train_credit.py     # linear vs RBF + fairness check
├── src/                # config, data, features, pipelines, evaluation, eda, plots
├── tests/              # unit tests
├── data/               # *.csv.dvc pointers (dvc pull fetches bank-full.csv, credit_card_default.csv)
└── outputs/            # figures and metrics
```

## Usage

```bash
pip install -r requirements.txt
dvc pull                 # from the repository root: fetches the data (DVC, stored on DagsHub)
python run_eda.py
python train_bank.py      # ~16 min
python train_credit.py    # ~5 min
python -m pytest
```
