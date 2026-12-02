# Diabetes risk score: exploratory data analysis

## Structure
- 100,000 rows × 28 features (19 numeric).
- Missing values: 0; duplicate rows: 0.

![](eda_diabetes_distributions.png)

## Numeric columns
|                                    |   mean |   median |   mode |   std |    min |    max |   skew |   outliers_% |
|:-----------------------------------|-------:|---------:|-------:|------:|-------:|-------:|-------:|-------------:|
| age                                |  50.12 |    50.00 |  52.00 | 15.60 |  18.00 |  90.00 |   0.08 |         0.00 |
| alcohol_consumption_per_week       |   2.00 |     2.00 |   2.00 |  1.42 |   0.00 |  10.00 |   0.70 |         0.46 |
| physical_activity_minutes_per_week | 118.91 |   100.00 |  59.00 | 84.41 |   0.00 | 833.00 |   1.39 |         3.20 |
| diet_score                         |   5.99 |     6.00 |   5.70 |  1.78 |   0.00 |  10.00 |  -0.07 |         0.34 |
| sleep_hours_per_day                |   7.00 |     7.00 |   7.00 |  1.09 |   3.00 |  10.00 |  -0.01 |         0.90 |
| screen_time_hours_per_day          |   6.00 |     6.00 |   5.80 |  2.47 |   0.50 |  16.80 |   0.08 |         0.30 |
| bmi                                |  25.61 |    25.60 |  25.40 |  3.59 |  15.00 |  39.20 |   0.01 |         0.74 |
| waist_to_hip_ratio                 |   0.86 |     0.86 |   0.86 |  0.05 |   0.67 |   1.06 |   0.01 |         0.27 |
| systolic_bp                        | 115.80 |   116.00 |  90.00 | 14.28 |  90.00 | 179.00 |   0.22 |         0.53 |
| diastolic_bp                       |  75.23 |    75.00 |  75.00 |  8.20 |  50.00 | 110.00 |   0.01 |         0.73 |
| heart_rate                         |  69.63 |    70.00 |  71.00 |  8.37 |  40.00 | 105.00 |  -0.02 |         0.85 |
| cholesterol_total                  | 185.98 |   186.00 | 188.00 | 32.01 | 100.00 | 318.00 |   0.03 |         0.31 |
| hdl_cholesterol                    |  54.04 |    54.00 |  55.00 | 10.27 |  20.00 |  98.00 |  -0.00 |         0.56 |
| ldl_cholesterol                    | 103.00 |   102.00 |  50.00 | 33.39 |  50.00 | 263.00 |   0.32 |         0.35 |
| triglycerides                      | 121.46 |   121.00 |  30.00 | 43.37 |  30.00 | 344.00 |   0.10 |         0.30 |
| glucose_fasting                    | 111.12 |   111.00 | 110.00 | 13.60 |  60.00 | 172.00 |   0.05 |         0.74 |
| glucose_postprandial               | 160.04 |   160.00 | 154.00 | 30.94 |  70.00 | 287.00 |   0.03 |         0.63 |
| insulin_level                      |   9.06 |     8.79 |   2.00 |  4.95 |   2.00 |  32.22 |   0.42 |         0.33 |
| hba1c                              |   6.52 |     6.52 |   6.48 |  0.81 |   4.00 |   9.80 |   0.03 |         0.62 |

- Skewed (|skew| > 1): physical_activity_minutes_per_week. Outliers are counted, not removed: boosted trees split on thresholds, so extreme values do not distort them.

## Target
- `diabetes_risk_score`: mean 30.22, median 29.00, std 9.06, range 2.7 to 67.2, skew 0.51.

## Relationship with the target
Spearman correlation with the target:

|                                    |   spearman |
|:-----------------------------------|-----------:|
| age                                |       0.52 |
| glucose_fasting                    |       0.45 |
| physical_activity_minutes_per_week |      -0.35 |
| systolic_bp                        |       0.33 |
| bmi                                |       0.32 |
| hba1c                              |       0.31 |
| glucose_postprandial               |       0.26 |
| waist_to_hip_ratio                 |       0.24 |

## Target by group (bias check)
| column                  | group        |   rows |   mean_target |
|:------------------------|:-------------|-------:|--------------:|
| family_history_diabetes | 0            |  78059 |          26.7 |
| family_history_diabetes | 1            |  21941 |          42.8 |
| age                     | (17.0, 39.0] |  25573 |          24.5 |
| age                     | (39.0, 50.0] |  25607 |          28.8 |
| age                     | (50.0, 61.0] |  25103 |          31.9 |
| age                     | (61.0, 90.0] |  23717 |          36.2 |
| gender                  | Female       |  50216 |          30.2 |
| gender                  | Male         |  47771 |          30.2 |
| gender                  | Other        |   2013 |          30.1 |

## Notes that shape the model
- 100,000 rows (the notebooks used 10,000-20,000). The data is synthetic.
- `diabetes_stage` and `diagnosed_diabetes` are later diagnoses, not inputs to a risk score: they are excluded.
- No missing values. Income and education are ordered categories and get their rank; other categories are encoded inside the model pipeline.
- The notebooks capped and log-transformed the target before splitting; here the target is left as is.
