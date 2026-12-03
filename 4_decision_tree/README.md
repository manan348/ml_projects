# Decision Trees

Two leakage-free decision tree projects. Preprocessing runs inside scikit-learn pipelines, variants are compared with cross-validation on the training set, and the test set is scored once.

## 1. California Housing (regression)

`decision_tree_regression.py` · 20,640 districts; the target is capped at $500,001

| Test set | Baseline | Tuned tree (log target) |
|---|---|---|
| R² | 0.730 | 0.751 |
| RMSE | $59,362 | $57,008 |
| MAE | $41,717 | $37,674 |

- Median income dominates. A single tree reaches about R² 0.75; ensembles (`5_random_forest`, `6_gradient_boosting`) improve on this.

## 2. Olist Deliveries and Reviews (classification)

`decision_tree_classification.py` · [Olist e-commerce data](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), 95,810 orders

Two targets: `is_late` (6.7% of orders, predicted at purchase) and `bad_review` (21.1%, predicted after delivery). Thresholds are tuned on out-of-fold training predictions.

| Test set | is_late | bad_review |
|---|---|---|
| PR-AUC (chance) | 0.205 (0.067) | 0.493 (0.211) |
| ROC-AUC | 0.731 | 0.692 |
| F1 | 0.284 | 0.441 |

- Scores are lower than the original notebook's because its features leaked the target (`review_score` was an input and post-delivery dates were used).
- Days late drives bad reviews; purchase month, promised delivery time and distance drive lateness.
- SMOTE reduced performance once applied correctly inside cross-validation.

## Structure

```
4_decision_tree/
├── decision_tree_regression.py
├── decision_tree_classification.py
├── decision_tree_*.ipynb    # original notebooks, kept for reference
├── tracking.py              # optional MLflow / DagsHub logging (--track)
├── *.csv.dvc                # dataset pointers
├── dvc.yaml
└── outputs/
```

## Usage

```bash
pip install -r requirements.txt
dvc pull                                  # from the repository root
python decision_tree_regression.py        # ~2 min
python decision_tree_classification.py    # ~40 min
```
