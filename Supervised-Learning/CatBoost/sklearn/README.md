# CatBoost estimator interface

Run from the [module root](../README.md#quick-start).

| Command | What to inspect |
|---|---|
| `python sklearn/projects.py` | [House prices, fraud detection, Iris classification and grouped ranking](projects.py) |
| `python sklearn/tune.py` | [Grid search, randomized search and Optuna on identical training folds](tune.py) |

The [search report](../outputs/search.json) contains cross-validation estimates. The independent [churn trainer](../production/churn.py) uses early stopping and an explicitly ordered configuration.
