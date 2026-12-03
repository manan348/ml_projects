# Machine Learning Projects

Supervised learning projects organised by algorithm. Each folder contains its own README with methodology and results.

| Folder | Projects |
|---|---|
| [`1-linear_regression`](1-linear_regression) | Student performance, marketing sales |
| [`2-logistic_regression`](2-logistic_regression) | Purchase prediction, hypertension, math performance, air quality |
| [`3_knn`](3_knn) | Credit-card fraud detection, concrete strength |
| [`4_decision_tree`](4_decision_tree) | California housing, Olist deliveries and reviews |
| [`5_random_forest`](5_random_forest) | Rain prediction (weatherAUS), California housing |
| [`6_gradient_boosting`](6_gradient_boosting) | Heart disease, diabetes risk score, movie ranking |
| [`7_svm`](7_svm) | Bank marketing, credit-card default |

## Data and pipelines

The repository is a single [DVC](https://dvc.org) project. Datasets are stored on [DagsHub](https://dagshub.com/manan348/ml_projects) and referenced in Git by `*.dvc` pointer files. Folders 3 to 7 define `dvc.yaml` pipelines that link each dataset to its training stages, metrics and plots.

```bash
git clone https://github.com/manan348/ml_projects.git
cd ml_projects
pip install dvc
dvc pull           # download all datasets
dvc dag            # view the pipeline graph
dvc repro          # re-run stages whose data or code changed
dvc metrics show   # compare metrics across projects
```

MovieLens 1M (used in `6_gradient_boosting`) cannot be redistributed and must be downloaded separately.

## Contributing changes

```bash
dvc add <path/to/new_dataset.csv>   # when adding data
dvc repro
git add . && git commit -m "<message>"
dvc push                             # data to DagsHub
git push                             # code to GitHub (mirrored to DagsHub)
```

## License

MIT. See [LICENSE](LICENSE).
