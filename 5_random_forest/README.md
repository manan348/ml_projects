# Random Forest

Two leakage-free random forest projects written as a Python package (`src/`) with entry-point scripts. Preprocessing runs inside pipelines and the test set is scored once.

## 1. Rain Tomorrow (classification)

[Rain in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package), 145k daily records from 49 stations. The full EDA report is in [`outputs/eda_summary.md`](outputs/eda_summary.md).

- 22% rainy days, so PR-AUC is the main metric.
- Missing values (up to 48%) depend on station equipment; they are handled with median imputation and missing flags.
- The data is split by date (test period: Nov 2015 to Jun 2017).

| Model (test set) | PR-AUC | ROC-AUC | F1 | Recall |
|---|---|---|---|---|
| Always "No" | 0.223 | 0.500 | 0 | 0 |
| Logistic regression | 0.687 | 0.866 | 0.636 | 0.671 |
| Random forest | 0.718 | 0.878 | 0.653 | 0.701 |

- Tuning the decision threshold helped more than class weights or SMOTE.
- Cross-validation (0.716) and test (0.718) agree, so there is no leakage.
- Recall is lower at dry stations (0.61 vs 0.75 at wet stations).

## 2. California Housing (regression)

| Model (test set) | R² | RMSE |
|---|---|---|
| Decision tree (`4_decision_tree`) | 0.751 | $57,008 |
| Random forest | 0.831 | $46,918 |

## Fixes from the original notebooks

- Imputation, feature selection and SMOTE were fitted before the split, leaking test data.
- Missing labels were filled with "No" instead of being dropped.
- Only the first 10,000 rows (4 of 49 stations) were used, with a random split.
- The "regression" notebook contained a classifier.

## Structure

```
5_random_forest/
├── run_eda.py
├── train_classifier.py
├── train_regressor.py
├── src/        # data, features, pipelines, validation, metrics, eda, plots, tracking
├── tests/
├── data/       # *.csv.dvc pointers
├── dvc.yaml
└── outputs/
```

## Usage

```bash
pip install -r requirements.txt
dvc pull                      # from the repository root
python run_eda.py
python train_classifier.py    # ~50 min (--fast for a quick run)
python train_regressor.py     # ~40 min (--fast for a quick run)
python -m pytest
```
