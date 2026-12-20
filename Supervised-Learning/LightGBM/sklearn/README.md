# Estimator interface

Run from the [module root](../README.md#quick-start).

| Command | What to inspect |
|---|---|
| `python sklearn/projects.py` | [Four regression losses, validation-based threshold selection, Iris classification and grouped ranking](projects.py) |
| `python sklearn/tune.py` | [Fold-local preprocessing, randomized search and Optuna](tune.py) |

Compare [search results](../outputs/search.json) on the same three training folds. The native [churn model](../production/churn.py) uses categorical splits and early stopping in a separate experiment.
