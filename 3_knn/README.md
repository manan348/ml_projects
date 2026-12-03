# K-Nearest Neighbors

Two leakage-free KNN projects. Data is split first, preprocessing is fitted on training data only, and the test set is scored once.

## 1. Credit-Card Fraud Detection

`knn_classification.py` · [Kaggle dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), 284,807 transactions, 0.17% fraud

Compares a SMOTE baseline with variants that reduce or remove oversampling and tune the decision threshold on a validation split.

| Test set (148 frauds) | Baseline | Final model |
|---|---|---|
| PR-AUC | 0.480 | 0.811 |
| Precision | 0.309 | 0.981 |
| Recall | 0.824 | 0.682 |
| F1 | 0.449 | 0.805 |
| False alarms | 273 | 2 |

- The gain comes from removing 1:1 SMOTE, which inflated fraud probabilities, and from tuning the threshold. The final model is KNN (k = 40, distance-weighted) without `Time` and with log-scaled `Amount`.
- Higher precision costs recall (101 of 148 frauds caught vs 122); a lower threshold trades the other way.
- Accuracy is uninformative here: always predicting "no fraud" scores 99.83%.

## 2. Concrete Compressive Strength

`knn_regression.py` · [UCI dataset](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength), 1,030 mixtures

Duplicate recipes are merged before splitting; outliers are removed from the training set only. Hyperparameters are tuned with 5-fold CV.

| Metric | Value |
|---|---|
| CV RMSE | 7.79 MPa |
| Test RMSE | 8.14 MPa |
| Test R² | 0.723 |

- Age, cement and superplasticizer are the most important inputs.
- Best model: k = 3, distance weights. Tree-based models are likely to do better on this non-linear problem.

## Structure

```
3_knn/
├── knn_classification.py
├── knn_regression.py
├── tracking.py          # optional MLflow / DagsHub logging (--track)
├── creditcard.csv.dvc
├── Concrete_Data.xls.dvc
├── dvc.yaml
└── outputs/
```

## Usage

```bash
pip install -r requirements.txt
dvc pull                        # from the repository root
python knn_regression.py        # ~1 min
python knn_classification.py    # ~10 min
```
