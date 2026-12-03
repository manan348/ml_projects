# Logistic Regression

Four classification studies: binary, multiclass and multi-output. All preprocessing is fitted inside scikit-learn pipelines on training data only.

| Notebook | Task | Data | Test result |
|---|---|---|---|
| `simple_logistic_regression.ipynb` | Purchase after an ad (binary) | 400 users | ROC-AUC 0.906 |
| `binary_regression.ipynb` | Hypertension from messy records (binary) | 1,000 records | ROC-AUC 0.455 (no signal) |
| `multinomial_regression.ipynb` | Math score Low / Medium / High | 1,000 students | Accuracy 0.810 |
| `multivariate-regression.ipynb` | CO, benzene, NOx levels (multi-output) | UCI Air Quality | Accuracy 0.84 / 0.98 / 0.84 |

## Key findings

- **Purchase prediction:** age is the strongest predictor (odds × 4.6 per standard deviation), then salary; balanced class weights raise buyer recall from 0.69 to 0.82.
- **Hypertension:** performance at chance level is the correct result. The dataset is synthetic with independent columns, and chi-square tests find no association (p = 0.32–0.86); the notebook focuses on data cleaning.
- **Math performance:** reading and writing scores carry almost all the signal; demographics alone barely beat the majority baseline (50% vs 48.5%).
- **Air quality:** evaluated on a chronological split (future data). Low-cost sensors classify CO and NOx with about 84% accuracy; benzene is near-perfect because one sensor tracks it closely (r = 0.98).

## Structure

```
2-logistic_regression/
├── simple_logistic_regression.ipynb
├── binary_regression.ipynb
├── multinomial_regression.ipynb
├── multivariate-regression.ipynb
├── *.csv.dvc          # dataset pointers
└── requirements.txt
```

## Usage

```bash
pip install -r requirements.txt
dvc pull        # from the repository root
jupyter lab
```
