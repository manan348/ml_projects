# Random Forest Projects

Two leakage-free random forest projects, written as a modular Python package:

1. **Classification:** will it rain tomorrow? ([Rain in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package), 145k daily records, 49 stations)
2. **Regression:** California housing prices, same data and split as `4_decision_tree`.

Each project splits the data first, keeps all preprocessing inside a pipeline, compares variants with cross-validation and scores the test set once.

## 1. Rain Tomorrow (classification)

**Key EDA findings** (full report: [`outputs/eda_summary.md`](outputs/eda_summary.md)):
- 22 % rainy days (imbalanced), so the main metric is **PR-AUC**, not accuracy.
- Up to 48 % missing values, tied to stations without instruments, handled with median imputation plus missing flags.
- Strong time and station effects, so the split is **by date** (test = Nov 2015 to Jun 2017).

**Test results:**

| Model | PR-AUC | ROC-AUC | F1 | Recall |
|---|---|---|---|---|
| Always "No" | 0.223 | 0.500 | 0 | 0 |
| Logistic regression | 0.687 | 0.866 | 0.636 | 0.671 |
| **Random forest** (threshold 0.325) | **0.718** | **0.878** | **0.653** | **0.701** |

- Tuning the decision threshold helped more than class weights or SMOTE.
- Cross-validation (0.716) and test (0.718) agree, so there is no leakage.
- Recall is lower at dry stations (0.61 vs 0.75 at wet ones).

## 2. California Housing (regression)

| Model (test set) | R² | RMSE |
|---|---|---|
| Single decision tree (`4_decision_tree`) | 0.751 | $57,008 |
| **Tuned random forest** | **0.831** | **$46,918** |

`median_income` is the most important feature.

## What was fixed from the original notebooks

- Fitting imputation, scaling, feature selection and SMOTE before the split leaked test data into training.
- Missing labels were filled with "No" instead of being dropped.
- The weather notebook used only the first 10,000 rows (4 of 49 stations) and a random split.
- The "regression" notebook actually contained a classifier.

## Project structure

```
5_random_forest/
├── run_eda.py            # EDA report
├── train_classifier.py   # rain tomorrow
├── train_regressor.py    # housing prices
├── src/                  # data, features, pipelines, validation, metrics, eda, plots, tracking
├── tests/                # unit tests
├── data/                 # *.csv.dvc pointers (dvc pull fetches weatherAUS.csv, housing.csv)
└── outputs/              # figures and metrics
```

## Usage

```bash
pip install -r requirements.txt
dvc pull                 # from the repository root: fetches the data (DVC, stored on DagsHub)
python run_eda.py
python train_classifier.py     # ~50 min (add --fast for a quick run)
python train_regressor.py      # ~40 min (add --fast for a quick run)
python -m pytest
```

Add `--track` to log runs with MLflow / DagsHub.
