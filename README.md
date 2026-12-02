# Machine Learning Projects

One project per algorithm, from linear regression to gradient boosting. Code is on [GitHub](https://github.com/manan348/ml_projects); [DagsHub](https://dagshub.com/manan348/ml_projects) mirrors it and also stores the datasets (DVC) and the pipelines.

| Folder | Topic |
|---|---|
| `1-linear_regression` | student performance, marketing sales (notebooks) |
| `2-logistic_regression` | binary, multinomial and multi-output logistic regression (notebooks) |
| `3_knn` | credit-card fraud detection, concrete strength |
| `4_decision_tree` | California housing, Olist late deliveries and bad reviews |
| `5_random_forest` | rain tomorrow (weatherAUS), California housing |
| `6_gradient_boosting` | heart disease, diabetes risk score, MovieLens ranking |
| `7_svm` | bank marketing (kernel comparison), credit-card default |

## Data and pipelines (DVC)

The whole repository is **one DVC project**: datasets are not stored in Git but as small `*.dvc` pointer files, with the data itself on DagsHub storage. Folders 3–7 each have a `dvc.yaml` pipeline (data → EDA / training → metrics and plots); together they form one DAG.

```bash
git clone https://github.com/manan348/ml_projects.git
cd ml_projects
pip install dvc
dvc pull          # downloads every dataset
dvc dag           # shows how datasets, stages and outputs are connected
dvc repro         # re-runs only the stages whose data or code changed
dvc metrics show  # all metrics files in one table
```

The MovieLens data used in `6_gradient_boosting` may not be redistributed, so it is not in DVC; download it as described in that folder's README.

## Publishing changes

DagsHub mirrors GitHub, so code goes to GitHub and data goes to DagsHub storage:

```bash
dvc add <folder>/data/new_file.csv    # only when adding a dataset
dvc repro                              # refresh pipeline outputs if something changed
git add . && git commit -m "..."
dvc push                               # data -> DagsHub storage
git push                               # code -> GitHub -> mirrored to DagsHub
```

`dvc push` needs a DagsHub token, stored only locally: `dvc remote modify origin --local password <token>`.
