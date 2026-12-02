# Bank marketing: exploratory data analysis

## Structure
- 45,211 rows × 16 features; 7 numeric, 9 categorical / low-cardinality.
- Missing values: 0; duplicate rows: 0.

![](eda_bank_distributions.png)

## Numeric columns
|          |    mean |   median |   mode |     std |      min |       max |   skew |   outliers_% |
|:---------|--------:|---------:|-------:|--------:|---------:|----------:|-------:|-------------:|
| age      |   40.94 |    39.00 |  32.00 |   10.62 |    18.00 |     95.00 |   0.68 |         1.08 |
| balance  | 1362.27 |   448.00 |   0.00 | 3044.77 | -8019.00 | 102127.00 |   8.36 |        10.46 |
| day      |   15.81 |    16.00 |  20.00 |    8.32 |     1.00 |     31.00 |   0.09 |         0.00 |
| duration |  258.16 |   180.00 | 124.00 |  257.53 |     0.00 |   4918.00 |   3.14 |         7.16 |
| campaign |    2.76 |     2.00 |   1.00 |    3.10 |     1.00 |     63.00 |   4.90 |         6.78 |
| pdays    |   40.20 |    -1.00 |  -1.00 |  100.13 |    -1.00 |    871.00 |   2.62 |        18.26 |
| previous |    0.58 |     0.00 |   0.00 |    2.30 |     0.00 |    275.00 |  41.85 |        18.26 |

- Strongly skewed (|skew| > 1): balance, duration, campaign, pdays, previous. Outliers are counted, not removed.

## Target and class balance
- Positive class: **11.7%** (5,289 of 45,211), imbalance about 1 : 7.5.
- Always predicting the majority class gives 88.3% accuracy, so the main metric is **PR-AUC**, with ROC-AUC, recall and F1.

## Relationship with the target
Spearman correlation of numeric columns with the target:

|          |   spearman |
|:---------|-----------:|
| duration |       0.34 |
| previous |       0.17 |
| pdays    |       0.15 |
| balance  |       0.10 |
| campaign |      -0.08 |
| day      |      -0.03 |
| age      |      -0.01 |

## Target rate by group (bias check)
| column   | group        |   rows |   positive_rate_% |
|:---------|:-------------|-------:|------------------:|
| age      | (17.0, 33.0] |  13083 |              13.6 |
| age      | (33.0, 39.0] |  10279 |              10.3 |
| age      | (39.0, 48.0] |  10661 |               9.0 |
| age      | (48.0, 95.0] |  11188 |              13.3 |
| marital  | divorced     |   5207 |              11.9 |
| marital  | married      |  27214 |              10.1 |
| marital  | single       |  12790 |              14.9 |
| contact  | cellular     |  29285 |              14.9 |
| contact  | telephone    |   2906 |              13.4 |
| contact  | unknown      |  13020 |               4.1 |
| poutcome | failure      |   4901 |              12.6 |
| poutcome | other        |   1840 |              16.7 |
| poutcome | success      |   1511 |              64.7 |
| poutcome | unknown      |  36959 |               9.2 |

## Notes that shape the model
- `duration` (call length) is only known after the call; its correlation with the target is 0.34, the strongest of all columns. It is removed to keep the model usable before a call.
- Rows are in date order (May 2008 to Nov 2010). The notebooks used only the first 20,000 rows: success rate 4.6% vs 11.7% overall, months may, jun, jul, aug only, and 0 previously contacted clients (vs 8,257 overall). All rows are used here.
- `pdays = -1` means 'never contacted'; it becomes a flag plus a clean day count instead of a fake number.
- `balance`, `campaign` and `previous` are heavily skewed; SVM distances need a log transform and scaling.
