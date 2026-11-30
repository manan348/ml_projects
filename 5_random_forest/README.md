# Random Forest Projects

Two end-to-end, leakage-free random forest projects, written as a modular Python package (`src/`) with three entry scripts:

1. **Classification:** will it rain tomorrow? Australian weather data (`run_eda.py` → `train_classifier.py`).
2. **Regression:** California housing prices (`train_regressor.py`), with the same data and protocol as `4_decision_tree`, so the forest can be compared directly with a single tree.

Both projects split the data first, fit every preprocessing step inside a scikit-learn / imbalanced-learn pipeline (so only on training folds), compare several variants with cross-validation on the training data, and use the test set exactly once. Figures and a metrics JSON go to `outputs/`.

This code replaces two earlier Jupyter notebooks, which are not included in this repository. The section [What was wrong in the notebooks](#what-was-wrong-in-the-notebooks) explains why they were rewritten.

---

## Project 1: Rain Tomorrow (Classification)

**Scripts:** `run_eda.py` (data analysis only) → `train_classifier.py` (modelling)
**Dataset:** [Rain in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package) (`data/weatherAUS.csv`): 145,460 daily observations from 49 stations, Nov 2007 to Jun 2017. Target: `RainTomorrow` (more than 1 mm of rain the next day).

### Step 1: Exploratory data analysis

`run_eda.py` writes a full report to [`outputs/eda_summary.md`](outputs/eda_summary.md) with 4 figures (distributions, missing values by station, class balance, correlations). Each finding below led to a modelling decision:

| Finding | Decision |
|---|---|
| 145,460 rows, no duplicate (station, date) pairs. `RainTomorrow` equals the next day's `RainToday` at the same station 100 % of the time. | The label really is tomorrow's rain. No feature may describe tomorrow (the usual leak, `RISK_MM`, is not in this file). |
| **Class imbalance:** 22.4 % rain vs 77.6 % no rain (about 1 : 3.5). Always predicting "no" scores 77.6 % accuracy. | Accuracy is misleading. Main metric: **PR-AUC** (average precision), plus ROC-AUC, F1, precision and recall. |
| 3,267 rows (2.2 %) have no label. | Dropped. The notebook filled them with the mode ("No"), which invents labels. |
| **Skew:** Rainfall mean 2.36 mm vs median 0 (skew 9.8). Evaporation skew 3.8. Everything else is roughly symmetric (mean ≈ median). | Impute with the median, not the mean. No log transforms or capping: tree splits don't change under monotonic transforms. |
| **Outliers** (1.5×IQR): Rainfall 17.6 %, everything else ≤ 2 %. These are real heavy-rain days. | Keep them. Capping them (as the notebook did) throws away the signal. |
| **Missing values:** Sunshine 48 %, Evaporation 43 %, Cloud 38–41 %, Pressure 10 %. 19 stations *never* record Sunshine, 16 never record Evaporation. | Missingness depends on the station. Use a median imputer **plus missing-indicator flags**, fitted on training folds only. |
| **Geographic bias:** rain rate ranges from 6.8 % (Woomera) to 36.5 % (Portland). | Check test performance per station and per climate group (dry / moderate / wet). |
| **Temporal structure:** 2007–08 are sparse, the rain rate peaks in winter (19 %–27 % by month), and one weather system hits many stations on the same day. | **Split by date**, not randomly. Cross-validation uses expanding date-based folds. Month and day-of-year enter as sin/cos features. |
| Strongest signals: Humidity3pm (mutual information 0.118), Sunshine, Cloud3pm, Rainfall, RainToday. Highly correlated pairs: MaxTemp/Temp3pm 0.98, Pressure9am/3pm 0.96. | All features are kept. Correlated features don't hurt a forest, but they split importance between them. |

### Step 2: Methodology

1. **Split by date:** train on Nov 2007 to Nov 2015 (113,748 rows) and test on 10 Nov 2015 to Jun 2017 (28,445 rows, all 49 stations). The rain rate is 22.4 % in train and 22.3 % in test, and the climate-group mix is similar.
2. **Pipeline** (`imblearn.Pipeline`, fitted per fold): row-wise features (TempChange, HumidityDiff, PressureDiff, WindSpeedMean, month and day-of-year sin/cos), then median imputation with missing flags for numeric columns, and a `"missing"` category plus `OrdinalEncoder` for categorical columns, then the model.
3. **Cross-validation:** 5 expanding folds on unique dates. All stations for a given day stay in the same fold, validation always comes after training, and a one-week gap separates them.
4. **Variants**, all through the same folds:

   | Variant | Description |
   |---|---|
   | Baselines | always "No"; "rain tomorrow = rain today"; logistic regression (scaled, one-hot, `class_weight='balanced'`) |
   | A | Random forest, 200 trees, no rebalancing |
   | A2 | as A with one-hot instead of ordinal encoding |
   | B | as A with `class_weight='balanced_subsample'` |
   | C | as A with **SMOTENC inside the pipeline**, so it only oversamples training folds and treats category codes as categories |
   | D | the best of A–C, tuned with `RandomizedSearchCV` (12 settings, scored on PR-AUC) |

5. **Threshold:** chosen to maximise F1 on **out-of-fold** predictions from the training period (0.325), never on the test set.
6. **Test set:** the final model is refit on all training data and scored once, then broken down by climate group, season and station.

### Step 3: Results

Cross-validation (training period, mean ± std over 5 date folds):

| Model | CV PR-AUC | CV ROC-AUC | Train PR-AUC |
|---|---|---|---|
| Always "No" | 0.226 | 0.500 | – |
| Rain tomorrow = rain today | 0.338 | 0.655 | – |
| Logistic regression | 0.693 ± 0.028 | 0.869 | 0.719 |
| **A: RF, no rebalancing** | **0.715 ± 0.023** | 0.876 | 1.000 |
| A2: RF, one-hot | 0.715 ± 0.024 | 0.876 | 0.998 |
| B: RF, balanced class weights | 0.713 ± 0.025 | 0.878 | 0.999 |
| C: RF + SMOTENC | 0.702 ± 0.031 | 0.873 | 1.000 |
| D: tuned RF (200 trees, depth 32, min leaf 2, sqrt features) | 0.715 ± 0.023 | 0.876 | 1.000 |

Test set (10 Nov 2015 to Jun 2017, 28,445 rows, scored once):

| | Always "No" | Rain today | Logistic reg. | RF @ 0.5 | **RF @ 0.325** |
|---|---|---|---|---|---|
| PR-AUC | 0.223 | 0.322 | 0.687 | 0.718 | **0.718** |
| ROC-AUC | 0.500 | 0.642 | 0.866 | 0.878 | **0.878** |
| F1 | 0 | 0.443 | 0.636 | 0.592 | **0.653** |
| Precision | 0 | 0.446 | 0.606 | 0.748 | 0.611 |
| Recall | 0 | 0.441 | 0.671 | 0.490 | **0.701** |
| Balanced accuracy | 0.500 | 0.642 | 0.773 | 0.721 | **0.786** |
| Accuracy | 0.777 | 0.753 | 0.829 | 0.849 | 0.834 |
| Brier score | 0.223 | 0.247 | 0.144 | 0.107 | 0.107 |

Bias check on the test set:

| Group | Rain rate | PR-AUC | ROC-AUC | Recall | Precision |
|---|---|---|---|---|---|
| Dry stations | 16.2 % | 0.675 | **0.888** | **0.614** | 0.613 |
| Moderate stations | 22.0 % | 0.705 | 0.871 | 0.705 | 0.603 |
| Wet stations | 29.3 % | 0.752 | 0.862 | 0.751 | 0.616 |
| Summer | 19.6 % | 0.682 | 0.872 | 0.662 | 0.589 |
| Winter | 27.4 % | 0.773 | 0.887 | 0.757 | 0.636 |

Stations whose recall is more than 15 points below the overall 0.70: **SalmonGums** (0.40), **Newcastle** (0.45), **Woomera** (0.45) and **Tuggeranong** (0.52).

![Test results](outputs/classification_test_results.png)

### Key findings

- **The forest beats every baseline but only narrowly beats logistic regression:** PR-AUC 0.718 vs 0.687 on test. Most of the signal is in a few near-monotonic features (Humidity3pm alone accounts for a 0.21 PR-AUC drop when shuffled, then Pressure3pm, WindGustSpeed and Temp3pm).
- **The threshold matters more than rebalancing.** Class weights (B) and SMOTE (C) did not improve PR-AUC, and SMOTE was the slowest and scored lowest. They only move the operating point. Lowering the threshold from 0.5 to 0.325 (chosen on training data) raises test recall from 0.49 to 0.70, with F1 rising from 0.59 to 0.65.
- **No leakage gap:** out-of-fold PR-AUC 0.716 vs test 0.718. The original notebook reported CV ROC-AUC 0.978 against 0.90 on its own test set, because SMOTE and imputation saw the validation data.
- **Tuning bought almost nothing** (0.715 → 0.715). Validation PR-AUC flattens after about 200 trees (0.683 with 25 trees, 0.703 with 300). It still rises with more training data (validation PR-AUC 0.669 → 0.702), while training PR-AUC stays at about 1.0: the trees memorise individual days, but averaging them still generalises.
- **The probabilities are well calibrated** (Brier 0.107, calibration curve close to the diagonal), so `predict_proba` can be read as a rain chance.
- **Dry stations are served worse, but this comes from the threshold, not the ranking.** Dry stations have the *highest* ROC-AUC (0.888) and the lowest recall (0.61). One global threshold of 0.325 is too high for places where the base rain rate is 7–16 %. Per-group thresholds, or station rain-rate features, would be the next step. Newcastle is the exception: its ranking is poor too (ROC-AUC 0.74).

---

## Project 2: California Housing (Regression)

**Script:** `train_regressor.py`
**Dataset:** `data/housing.csv`, 20,640 districts, target `median_house_value`. It is the same file and the same split (80/20, stratified on income bands, seed 42) as in `4_decision_tree`. 207 rows are missing `total_bedrooms`, and the target is capped at $500,001 for 4.8 % of rows.

### Methodology

1. **Split first**, then a pipeline: per-household ratios, median imputation, one-hot `ocean_proximity`, then `RandomForestRegressor`. No scaling.
2. **Variants**, each scored with 5-fold CV on the training set:

   | Variant | Description |
   |---|---|
   | A | default forest, 300 trees |
   | B | `RandomizedSearchCV` (15 settings) over `max_features`, `min_samples_leaf`, `max_depth`, `max_samples` |
   | C | as B, but trained on `log1p(price)` (`TransformedTargetRegressor`), still scored in dollars |

3. **Final model:** the variant with the lowest CV RMSE, refit and scored once on the test set. The out-of-bag RMSE against the number of trees shows when adding trees stops helping.

### Results

| Variant | CV RMSE | CV R² | Train R² |
|---|---|---|---|
| A: default forest | $50,510 ± 906 | 0.809 | 0.974 |
| **B: tuned (max_features 0.33, depth 30, min leaf 1)** | **$49,247 ± 975** | **0.819** | 0.975 |
| C: tuned, log target (max_features 0.7) | $50,154 ± 1,347 | 0.812 | 0.968 |

| Test set (4,128 districts) | Single tree (`4_decision_tree`) | RF baseline A | **RF final (B)** |
|---|---|---|---|
| R² | 0.751 | 0.823 | **0.831** |
| RMSE | $57,008 | $48,079 | **$46,918** |
| MAE | $37,674 | $31,673 | **$31,475** |

Out-of-bag RMSE by number of trees: 25 → $52,410, 100 → $49,363, 300 → $48,676, 500 → $48,425.

### Key findings

- **The forest beats the best single tree by about $10,000 RMSE** (R² 0.751 → 0.831) on the same split. Averaging many decorrelated trees reduces variance, which is the main weakness of one deep tree.
- **Decorrelation matters most:** the best setting considers only 33 % of features per split and grows the trees fully (min leaf 1, depth 30). Unlike a single tree, a forest gains from deep trees, because averaging cancels their variance.
- **Tuning adds a little** (CV RMSE $50.5k → $49.2k) over the defaults. The log target that helped the single tree is slightly worse here, and its scores vary more across folds.
- **Train R² of 0.975 vs test 0.831** looks like overfitting, but for a forest it is expected: every tree memorises its bootstrap sample. The out-of-bag error, which comes from rows each tree did not see, keeps falling up to 500 trees, so more trees never hurt, only cost time.
- **`median_income` dominates** (shuffling it raises RMSE by $41k), then `total_rooms`, `ocean_proximity` and `population`. The count columns rank high because they feed the per-household ratio features.
- The vertical band at $500k in `outputs/regression_actual_vs_predicted.png` is the capped target: no model can learn values above the cap, and the forest under-predicts these districts.

---

## What was wrong in the notebooks

The two original notebooks are not published here. These are the problems the rewrite fixes.

### `random_forest_classification.ipynb` (weather)

- **Only `df.head(10000)` was used**, which covers 4 of the 49 stations (Albury, BadgerysCreek, Cobar, CoffsHarbour), so the results did not represent the data set.
- **Leakage before the split:** the median, KNN and mode imputers, IQR capping and log transforms were all fitted on the full data. **`SelectFromModel` feature selection was fitted on all of X, including the test rows.**
- **Invented labels:** missing `RainTomorrow` values were filled with the mode ("No").
- **SMOTE before cross-validation:** `GridSearchCV` ran on already-oversampled data, so synthetic copies of validation points leaked into training. That produced CV ROC-AUC 0.978 against 0.90 on test.
- **A random split on time-series data:** neighbouring days and stations share weather, so a random split overstates performance.
- ROC-AUC was computed on hard 0/1 predictions in one cell. `make_scorer(..., needs_proba=True)` was defined, never used, and is deprecated. `LabelEncoder` was reused across columns.
- Capping and log transforms do nothing for tree models. Capping Rainfall removed real heavy-rain days.
- Housekeeping: unused imports (`LinearRegression`, `StratifiedGroupKFold`, `StandardScaler`), duplicate plot cells (one switched global matplotlib to a dark theme), empty cells, out-of-order execution and a broken character in a comment.

### `random_forest_regression.ipynb`

- **It contained no regression:** it was a `RandomForestClassifier` on the Adult income data, nearly a copy of the classification work. Real regression now lives in `train_regressor.py`.
- **It scored against the wrong test set:** the "Option B" grid search trains on the SMOTE split but predicts `X_test` from the Option A split and scores against `y_test1`. It only works because both splits used the same seed.
- **The threshold was chosen on the test set**, and the SMOTE resampling happened before `GridSearchCV`, so the CV F1 of 0.87 was inflated (test F1 0.70).
- One `LabelEncoder` was reused for every column. A "grid search" over a single point had stale output ("6 candidates" for 1 combination). Two cells were exact duplicates, and 25 of 54 cells were empty.

---

## Requirements

```bash
pip install -r requirements.txt            # numpy, pandas, scikit-learn, imbalanced-learn, matplotlib, seaborn, tabulate, pytest
pip install -r requirements-dagshub.txt    # optional: dvc, mlflow, dagshub
```

## Project structure

```
5_random_forest/
├── run_eda.py               # entry point: EDA report for weatherAUS
├── train_classifier.py      # entry point: RainTomorrow (baselines, RF variants A-D, threshold, bias analysis)
├── train_regressor.py       # entry point: California housing (3 forest variants)
├── src/
│   ├── config.py            # paths, seed, column lists, physical ranges
│   ├── data.py              # loading, time-based split, housing split, climate groups
│   ├── features.py          # row-wise feature engineering (leakage-free)
│   ├── pipelines.py         # preprocessing + model pipelines (imputation, encoding, SMOTENC)
│   ├── validation.py        # date-based CV folds, out-of-fold predictions, CV scoring
│   ├── metrics.py           # classification metrics, F1 threshold, per-group metrics, RMSE
│   ├── eda.py               # one function per EDA section, builds the Markdown report
│   ├── plots.py             # all figures
│   └── tracking.py          # optional MLflow / DagsHub tracking (--track)
├── tests/                   # pytest unit tests (folds, features, metrics)
├── data/
│   ├── weatherAUS.csv       # 14 MB
│   └── housing.csv          # 1.4 MB (same file as 4_decision_tree)
├── outputs/                 # figures, eda_summary.md, *_metrics.json
├── requirements.txt / requirements-dagshub.txt
└── README.md
```

## Usage

Run from this folder:

```bash
python run_eda.py              # about 2 minutes
python train_classifier.py     # about 50 minutes on 4 cores (add --fast for a ~20 minute check)
python train_regressor.py      # about 40 minutes on 4 cores (add --fast for a quick check)
python -m pytest               # unit tests, a few seconds
```

Every script takes `--out DIR` to write somewhere other than `outputs/`. All seeds are fixed to 42. Add `--track` to log a run with MLflow. Without configuration it writes a local `mlflow.db`. To log to DagsHub, set `DAGSHUB_REPO_OWNER`, `DAGSHUB_REPO_NAME` and `DAGSHUB_USER_TOKEN` first (see `4_decision_tree/README.md`).
