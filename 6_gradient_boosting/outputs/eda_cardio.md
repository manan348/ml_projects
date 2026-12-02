# Cardiovascular disease: exploratory data analysis

## Structure
- 68,593 rows × 13 features (7 numeric).
- Missing values: 0; duplicate rows: 17.

![](eda_cardio_distributions.png)

## Numeric columns
|                |   mean |   median |   mode |   std |    min |    max |   skew |   outliers_% |
|:---------------|-------:|---------:|-------:|------:|-------:|-------:|-------:|-------------:|
| height         | 164.41 |   165.00 | 165.00 |  7.91 | 120.00 | 207.00 |   0.02 |         0.66 |
| weight         |  74.12 |    72.00 |  65.00 | 14.30 |  30.00 | 200.00 |   0.99 |         2.53 |
| ap_hi          | 126.68 |   120.00 | 120.00 | 16.69 |  70.00 | 240.00 |   0.94 |         1.47 |
| ap_lo          |  81.31 |    80.00 |  80.00 |  9.45 |  40.00 | 182.00 |   0.37 |         5.10 |
| age_years      |  53.29 |    53.94 |  54.05 |  6.76 |  29.56 |  64.92 |  -0.31 |         0.01 |
| bmi            |  27.46 |    26.35 |  23.88 |  5.26 |  10.73 | 108.17 |   1.35 |         2.87 |
| pulse_pressure |  45.37 |    40.00 |  40.00 | 11.67 |   0.00 | 140.00 |   1.31 |         7.54 |

- Skewed (|skew| > 1): bmi, pulse_pressure. Outliers are counted, not removed: boosted trees split on thresholds, so extreme values do not distort them.

## Target
- Positive class **49.5%** (33,939 of 68,593): balanced, so accuracy and ROC-AUC are both meaningful.

## Relationship with the target
Spearman correlation with the target:

|                |   spearman |
|:---------------|-----------:|
| ap_hi          |       0.45 |
| pulse_pressure |       0.36 |
| ap_lo          |       0.36 |
| age_years      |       0.24 |
| bmi            |       0.20 |
| weight         |       0.18 |
| height         |      -0.01 |

## Target by group (bias check)
| column      | group        |   rows |   positive_rate_% |
|:------------|:-------------|-------:|------------------:|
| gender      | 1            |  44673 |              49.2 |
| gender      | 2            |  23920 |              50.0 |
| age_years   | (29.0, 48.0] |  17155 |              35.0 |
| age_years   | (48.0, 54.0] |  17164 |              44.6 |
| age_years   | (54.0, 58.0] |  17128 |              53.6 |
| age_years   | (58.0, 65.0] |  17146 |              64.8 |
| cholesterol | 1            |  51430 |              43.5 |
| cholesterol | 2            |   9298 |              59.6 |
| cholesterol | 3            |   7865 |              76.2 |

## Notes that shape the model
- Raw data: 70,000 rows. Removed as data-entry errors: systolic BP outside 70-250 (229), diastolic outside 40-200 (1012), height outside 120-220 cm (53), weight outside 30-200 kg (7), systolic below diastolic (1234), plus 24 duplicates -> 68,593 rows. Raw ap_hi ranged -150 to 16,020.
- The notebooks used only the first 30,000 rows and clipped blood pressure instead of removing impossible values.
- `age` is in days; it becomes `age_years`. BMI and pulse pressure (systolic - diastolic) are added.
- `gender` 1 = women, 2 = men; test metrics are checked per gender and age group.
