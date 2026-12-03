# Linear Regression

Two regression studies: predictive modelling with scikit-learn and statistical inference with statsmodels.

## 1. Student Performance

`linear_regression_student_performance.ipynb` · [Kaggle dataset](https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression), 10,000 rows (9,873 after removing duplicates)

Predicts a performance index (10–100) from study hours, previous scores, sleep, practice papers and extracurricular activities. OLS, Ridge and Lasso are compared with 5-fold cross-validation; scaling is fitted on training data only.

| Model | Test RMSE | Test R² | CV R² |
|---|---|---|---|
| OLS | 2.075 | 0.988 | 0.989 |
| Ridge / Lasso | 2.075 | 0.988 | 0.989 |

- Previous scores and study hours dominate (+2.85 points per additional hour).
- Regularisation adds nothing: there is no multicollinearity (all VIF ≈ 1).
- The near-perfect fit reflects a synthetic, almost linear dataset.

## 2. Marketing Sales

`multiple_linear_regression_marketing.ipynb` · 572 campaigns (569 after removing missing values)

Explains sales from TV budget tier, radio, social media and influencer spend. The data is split before feature selection; assumptions are tested (normality, homoscedasticity, VIF, Durbin-Watson) and inference uses HC3 robust standard errors.

| Selected model | CV R² | Test R² | Test RMSE |
|---|---|---|---|
| `Sales ~ C(TV) + Radio` | 0.900 | 0.915 | 28.3 |

| Term | Estimate | 95% CI |
|---|---|---|
| Intercept (High TV) | 217.6 | [206.5, 228.8] |
| TV = Low | -152.1 | [-160.8, -143.4] |
| TV = Medium | -73.5 | [-80.0, -67.0] |
| Radio (per USD 1M) | 2.89 | [2.52, 3.25] |

- TV budget tier is the main driver of sales; social media and influencer spend add no explanatory power.
- TV and radio budgets are strongly correlated, so coefficients describe associations rather than causal effects.

## Structure

```
1-linear_regression/
├── linear_regression_student_performance.ipynb
├── multiple_linear_regression_marketing.ipynb
├── Student_Performance.csv.dvc
├── marketing_sales_data.csv.dvc
└── requirements.txt
```

## Usage

```bash
pip install -r requirements.txt
dvc pull        # from the repository root
jupyter lab
```
