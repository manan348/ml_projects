# Support Vector Machines

Two leakage-free SVM projects written as a Python package (`src/`) with entry-point scripts. Scaling and encoding run inside pipelines fitted on training data. Kernel SVMs are tuned on a 10,000-row training sample, refit on the full training set and scored on the test set once.

## 1. Bank Marketing (kernel comparison)

[UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), 45,211 calls, 11.7% success. Call duration is excluded because it is only known after the call.

| Model (test set) | PR-AUC | ROC-AUC | F1 |
|---|---|---|---|
| Logistic regression | 0.412 | 0.772 | 0.379 |
| SVM linear | 0.408 | 0.772 | 0.382 |
| SVM RBF | 0.425 | 0.793 | 0.454 |
| SVM polynomial | 0.423 | 0.792 | 0.460 |
| SVM sigmoid | 0.375 | 0.753 | 0.373 |

- RBF and polynomial kernels outperform linear models slightly; the sigmoid kernel is weakest.

## 2. Credit-Card Default

[UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), 30,000 clients, 22% default.

| Model (test set) | PR-AUC | ROC-AUC | F1 |
|---|---|---|---|
| Logistic regression | 0.500 | 0.750 | 0.507 |
| SVM linear | 0.497 | 0.749 | 0.510 |
| SVM RBF | 0.494 | 0.763 | 0.531 |

- Repayment history carries most of the signal, so all models perform similarly.
- Recall is similar for women (0.56) and men (0.60) and across age groups.

## Fixes from the original notebooks

- A separate scaler was fitted on the test set; outlier handling ran before the split.
- A column-order bug swapped the scaled `duration` and `campaign` values.
- Call duration and the row ID were used as features.
- Only the first 20,000 bank records (May–August 2008) were used.

## Structure

```
7_svm/
├── run_eda.py
├── train_bank.py
├── train_credit.py
├── src/        # data, features, pipelines, evaluation, eda, plots
├── tests/
├── data/       # *.csv.dvc pointers
├── dvc.yaml
└── outputs/
```

## Usage

```bash
pip install -r requirements.txt
dvc pull                  # from the repository root
python run_eda.py
python train_bank.py      # ~16 min
python train_credit.py    # ~5 min
python -m pytest
```
