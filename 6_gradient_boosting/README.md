# Gradient Boosting Projects

Three leakage-free gradient boosting projects, written as a modular Python package:

1. **Heart disease** ([cardio_train](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset), 70k patients): scikit-learn GB vs XGBoost vs LightGBM vs CatBoost.
2. **Diabetes risk score** (synthetic, 100k rows): regression, boosting vs a linear baseline.
3. **Movie ranking** ([MovieLens 1M](https://grouplens.org/datasets/movielens/1m/)): CatBoost learning-to-rank vs popularity baselines.

Each model is tuned with cross-validation on the training set only and scored on the test set once.

## 1. Heart disease (classification)

**Key EDA findings** ([`outputs/eda_cardio.md`](outputs/eda_cardio.md)):
- 1,383 records were impossible (blood pressure from -150 to 16,020, systolic below diastolic, and so on); they and 24 duplicates are removed, leaving 68,593.
- The classes are balanced (49.5 % with disease), so accuracy and ROC-AUC are both meaningful.

| Model (test set) | ROC-AUC | Accuracy | Training time |
|---|---|---|---|
| Logistic regression | 0.793 | 0.729 | <1 s |
| scikit-learn GB | 0.803 | 0.736 | 25 s |
| XGBoost | 0.803 | 0.736 | 2 s |
| LightGBM | 0.803 | 0.736 | 2 s |
| CatBoost | 0.803 | 0.735 | 9 s |

- All four libraries tie; on this data the choice of library matters far less than training speed.
- Systolic blood pressure is by far the most important feature, followed by age and cholesterol.
- Results are similar for women and men (ROC-AUC 0.806 vs 0.799).

## 2. Diabetes risk score (regression)

| Model (test set) | RMSE | R² |
|---|---|---|
| Linear regression | 0.745 | 0.9933 |
| scikit-learn GB | 0.234 | 0.9993 |
| **XGBoost** | **0.200** | **0.9995** |
| LightGBM | 0.228 | 0.9994 |

- The score is an almost exact formula of 8 inputs (family history, age, physical activity, BMI, HDL, diet, screen time, triglycerides); all other columns have zero importance.
- A linear model already explains 99.3 %; boosting captures the remaining non-linear part and cuts the error by a factor of 3–4.
- `diabetes_stage` and `diagnosed_diabetes` are later diagnoses, so they are not used as inputs.

## 3. Movie ranking (learning to rank)

Each user's newest 20 % of ratings form the test set (the model predicts future taste from past ratings); the task is to order each user's test movies by how much they liked them.

| Ranker (test set, 6,040 users) | NDCG@10 |
|---|---|
| Random order | 0.698 |
| Most popular first | 0.768 |
| User's genre taste | 0.733 |
| Highest average rating first | 0.818 |
| **CatBoost ranker (YetiRank)** | **0.821** |

- An honest result: once the label leak is removed, the movie's average rating explains almost everything, and CatBoost beats that simple baseline only slightly.
- Feature importance confirms it: `movie_mean` dominates, then the user's genre preference.
- NDCG is high even for random order because users mostly rate movies they chose to watch (and liked).

## What was fixed from the original notebooks

- **Ranking:** the rating (the label itself) was a feature, and user/movie averages included test ratings, which is why NDCG was 1.0. The test set was also used for early stopping.
- Outlier capping, log transforms and encoders were fitted on all the data before the split; the diabetes target was capped and logged.
- Only the first 30,000 (cardio) or 10,000–20,000 (diabetes) rows were used, and impossible blood-pressure values were kept.
- Notebooks crashed (`roc_curve` not imported, an indentation error) or were stopped half-way.

## Project structure

```
6_gradient_boosting/
├── run_eda.py            # EDA reports for the three datasets
├── train_cardio.py       # 4 boosting libraries + logistic regression
├── train_diabetes.py     # 3 boosting libraries + linear regression
├── train_ranking.py      # CatBoost ranker + baselines
├── src/                  # config, data, features, models, evaluation, ranking, eda, plots
├── tests/                # unit tests
├── data/                 # *.csv.dvc pointers (dvc pull); MovieLens goes in data/ml-1m/ (not included)
└── outputs/              # figures and metrics
```

## Usage

```bash
pip install -r requirements.txt
dvc pull                 # from the repository root: fetches cardio and diabetes data (DVC, stored on DagsHub)
python run_eda.py
python train_cardio.py   # ~11 min
python train_diabetes.py # ~16 min
python train_ranking.py  # ~45 min; needs MovieLens 1M in data/ml-1m/ (licence forbids redistribution)
python -m pytest
```
