# Gradient Boosting

Three leakage-free projects comparing scikit-learn GB, XGBoost, LightGBM and CatBoost, written as a Python package (`src/`) with entry-point scripts. Models are tuned with cross-validation on the training set and the test set is scored once.

## 1. Heart Disease (classification)

[Cardiovascular disease dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset), 70,000 patients. 1,383 impossible records (for example blood pressure of 16,020) and 24 duplicates are removed.

| Model (test set) | ROC-AUC | Accuracy | Training time |
|---|---|---|---|
| Logistic regression | 0.793 | 0.729 | <1 s |
| scikit-learn GB | 0.803 | 0.736 | 25 s |
| XGBoost | 0.803 | 0.736 | 2 s |
| LightGBM | 0.803 | 0.736 | 2 s |
| CatBoost | 0.803 | 0.735 | 9 s |

- All four libraries perform equally; they differ mainly in training speed.
- Systolic blood pressure is the most important feature. Results are similar for women and men.

## 2. Diabetes Risk Score (regression)

Synthetic dataset, 100,000 rows. Later diagnoses (`diabetes_stage`, `diagnosed_diabetes`) are excluded from the inputs.

| Model (test set) | RMSE | R² |
|---|---|---|
| Linear regression | 0.745 | 0.9933 |
| scikit-learn GB | 0.234 | 0.9993 |
| XGBoost | 0.200 | 0.9995 |
| LightGBM | 0.228 | 0.9994 |

- The score is close to a fixed formula of eight inputs. Boosting captures its non-linear part and reduces error by a factor of three to four.

## 3. Movie Ranking (learning to rank)

[MovieLens 1M](https://grouplens.org/datasets/movielens/1m/), 6,040 users. Each user's most recent 20% of ratings form the test set.

| Ranker (test set) | NDCG@10 |
|---|---|
| Random order | 0.698 |
| Most popular first | 0.768 |
| Highest average rating first | 0.818 |
| CatBoost ranker (YetiRank) | 0.821 |

- Without the label leak, the movie's average rating explains most of the ranking; CatBoost improves on it only slightly.

## Fixes from the original notebooks

- The ranking model used the rating (the label) as a feature, giving NDCG of 1.0.
- Transformations and encoders were fitted before the split; the regression target was capped and log-transformed.
- Only 10,000–30,000 rows were used, and impossible blood-pressure values were kept.

## Structure

```
6_gradient_boosting/
├── run_eda.py
├── train_cardio.py
├── train_diabetes.py
├── train_ranking.py
├── src/        # data, features, models, evaluation, ranking, eda, plots
├── tests/
├── data/       # *.csv.dvc pointers; MovieLens goes in data/ml-1m/ (not included)
├── dvc.yaml
└── outputs/
```

## Usage

```bash
pip install -r requirements.txt
dvc pull                    # from the repository root
python run_eda.py
python train_cardio.py      # ~11 min
python train_diabetes.py    # ~16 min
python train_ranking.py     # ~45 min, requires MovieLens 1M in data/ml-1m/
python -m pytest
```
