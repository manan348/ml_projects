# Credit default: exploratory data analysis

## Structure
- 30,000 rows × 23 features; 20 numeric, 3 categorical / low-cardinality.
- Missing values: 0; duplicate rows: 56.

![](eda_credit_distributions.png)

## Numeric columns
|           |      mean |    median |     mode |       std |        min |        max |   skew |   outliers_% |
|:----------|----------:|----------:|---------:|----------:|-----------:|-----------:|-------:|-------------:|
| LIMIT_BAL | 167484.32 | 140000.00 | 50000.00 | 129747.66 |   10000.00 | 1000000.00 |   0.99 |         0.56 |
| AGE       |     35.49 |     34.00 |    29.00 |      9.22 |      21.00 |      79.00 |   0.73 |         0.91 |
| PAY_0     |     -0.02 |      0.00 |     0.00 |      1.12 |      -2.00 |       8.00 |   0.73 |        10.43 |
| PAY_2     |     -0.13 |      0.00 |     0.00 |      1.20 |      -2.00 |       8.00 |   0.79 |        14.70 |
| PAY_3     |     -0.17 |      0.00 |     0.00 |      1.20 |      -2.00 |       8.00 |   0.84 |        14.03 |
| PAY_4     |     -0.22 |      0.00 |     0.00 |      1.17 |      -2.00 |       8.00 |   1.00 |        11.69 |
| PAY_5     |     -0.27 |      0.00 |     0.00 |      1.13 |      -2.00 |       8.00 |   1.01 |         9.89 |
| PAY_6     |     -0.29 |      0.00 |     0.00 |      1.15 |      -2.00 |       8.00 |   0.95 |        10.26 |
| BILL_AMT1 |  51223.33 |  22381.50 |     0.00 |  73635.86 | -165580.00 |  964511.00 |   2.66 |         8.00 |
| BILL_AMT2 |  49179.08 |  21200.00 |     0.00 |  71173.77 |  -69777.00 |  983931.00 |   2.71 |         7.98 |
| BILL_AMT3 |  47013.15 |  20088.50 |     0.00 |  69349.39 | -157264.00 | 1664089.00 |   3.09 |         8.23 |
| BILL_AMT4 |  43262.95 |  19052.00 |     0.00 |  64332.86 | -170000.00 |  891586.00 |   2.82 |         8.74 |
| BILL_AMT5 |  40311.40 |  18104.50 |     0.00 |  60797.16 |  -81334.00 |  927171.00 |   2.88 |         9.08 |
| BILL_AMT6 |  38871.76 |  17071.00 |     0.00 |  59554.11 | -339603.00 |  961664.00 |   2.85 |         8.98 |
| PAY_AMT1  |   5663.58 |   2100.00 |     0.00 |  16563.28 |       0.00 |  873552.00 |  14.67 |         9.15 |
| PAY_AMT2  |   5921.16 |   2009.00 |     0.00 |  23040.87 |       0.00 | 1684259.00 |  30.45 |         9.05 |
| PAY_AMT3  |   5225.68 |   1800.00 |     0.00 |  17606.96 |       0.00 |  896040.00 |  17.22 |         8.66 |
| PAY_AMT4  |   4826.08 |   1500.00 |     0.00 |  15666.16 |       0.00 |  621000.00 |  12.90 |         9.98 |
| PAY_AMT5  |   4799.39 |   1500.00 |     0.00 |  15278.31 |       0.00 |  426529.00 |  11.13 |         9.82 |
| PAY_AMT6  |   5215.50 |   1500.00 |     0.00 |  17777.47 |       0.00 |  528666.00 |  10.64 |         9.86 |

- Strongly skewed (|skew| > 1): PAY_5, BILL_AMT1, BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6, PAY_AMT1, PAY_AMT2, PAY_AMT3, PAY_AMT4, PAY_AMT5, PAY_AMT6. Outliers are counted, not removed.

## Target and class balance
- Positive class: **22.1%** (6,636 of 30,000), imbalance about 1 : 3.5.
- Always predicting the majority class gives 77.9% accuracy, so the main metric is **PR-AUC**, with ROC-AUC, recall and F1.

## Relationship with the target
Spearman correlation of numeric columns with the target:

|           |   spearman |
|:----------|-----------:|
| PAY_0     |       0.29 |
| PAY_2     |       0.22 |
| PAY_3     |       0.19 |
| PAY_4     |       0.17 |
| LIMIT_BAL |      -0.17 |
| PAY_AMT1  |      -0.16 |
| PAY_5     |       0.16 |
| PAY_AMT2  |      -0.15 |

## Target rate by group (bias check)
| column    | group        |   rows |   positive_rate_% |
|:----------|:-------------|-------:|------------------:|
| SEX       | 1            |  11888 |              24.2 |
| SEX       | 2            |  18112 |              20.8 |
| EDUCATION | 1            |  10585 |              19.2 |
| EDUCATION | 2            |  14030 |              23.7 |
| EDUCATION | 3            |   4917 |              25.2 |
| EDUCATION | 4            |    468 |               7.1 |
| AGE       | (20.0, 28.0] |   8013 |              23.5 |
| AGE       | (28.0, 34.0] |   7683 |              19.4 |
| AGE       | (34.0, 41.0] |   6854 |              21.5 |
| AGE       | (41.0, 79.0] |   7450 |              24.0 |

## Notes that shape the model
- EDUCATION codes 0, 5, 6 and MARRIAGE code 0 are undocumented; they are merged into 'other'.
- `ID` is a row number, not a feature (the notebook trained on it).
- PAY_x is the repayment status (-2/-1/0 = paid on time, 1-8 = months late): the strongest predictors.
- Bill and payment amounts are heavily skewed (and bills can be negative), so they get a signed log transform.
- SEX, EDUCATION and AGE are protected or sensitive attributes: test metrics are checked per group.
