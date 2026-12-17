# XGBoost · Extreme Gradient Boosting

Derive split gain, build regularized trees in NumPy and trace a churn prediction back to individual feature contributions.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

The examples use Python 3.12 and XGBoost 3.4.1. Run from the repository root in PowerShell. This environment belongs to the XGBoost folder. If it already exists, skip creation.

```powershell
Set-Location Supervised-Learning/XGBoost
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r production/requirements.txt
python examples/compare.py
python from-scratch/newton.py
```

If activation is unavailable, replace `python` with `.\.venv\Scripts\python.exe` after creating the environment. The datasets are included or bundled with scikit-learn. A GPU is optional.

**First checkpoint** — The four-row example should print gains 6, 12 and 6, then updated predictions [5, 5, 7, 7]. Read [the derivation](theory/07_Leaf_Weights_and_Split_Gain/README.md) beside [the implementation](from-scratch/newton.py). Only NumPy and Python’s standard library are used to construct these trees.

## Core idea

Start with [one dataset and three models](theory/01_Introduction/README.md). Then build a tree by hand, check your arithmetic with NumPy and trace a deployed prediction back to its individual contributions. This module follows [Gradient Boosting](../Gradient-Boosting/README.md).

![One, five and thirty trees on the same held-out examples](outputs/visualizations/stages.png)

## Learning path

| # | Lesson | Exercise |
|---:|---|---|
| 1 | [Introduction](theory/01_Introduction/README.md) | Inspect three ensembles on one held-out curve |
| 2 | [Gradient boosting revision](theory/02_Gradient_Boosting_Revision/README.md) | Calculate the first residual update |
| 3 | [Mathematical foundation](theory/03_Mathematical_Foundation/README.md) | Derive the second-order objective |
| 4 | [Tree structure](theory/04_Tree_Structure/README.md) | Route an observation using a real tree dump |
| 5 | [Regularization](theory/05_Regularization/README.md) | Cost a tree with L1, L2 and gamma |
| 6 | [Gradients and Hessians](theory/06_Gradient_and_Hessian/README.md) | Check regression, binary and multiclass derivatives |
| 7 | [Leaf weights and split gain](theory/07_Leaf_Weights_and_Split_Gain/README.md) | Calculate all three candidate gains by hand |
| 8 | [Tree construction](theory/08_Tree_Construction/README.md) | Compare exact, approximate and histogram search |
| 9 | [Sparse data and missing values](theory/09_Sparsity_Aware_and_Missing_Values/README.md) | Learn default branches and contrast imputation |
| 10 | [Quantile sketches and histograms](theory/10_Quantile_Sketch_and_Histogram/README.md) | Build weighted bins and subtract histograms |
| 11 | [Regression](theory/11_XGBoost_Regression/README.md) | Compare five loss functions |
| 12 | [Classification](theory/12_XGBoost_Classification/README.md) | Convert scores to probabilities and compare multiclass strategies |
| 13 | [Hyperparameters](theory/13_Hyperparameters/README.md) | Use the 32-parameter guide |
| 14 | [Booster types](theory/14_Booster_Types/README.md) | Compare trees, DART dropout and the legacy linear booster |
| 15 | [Sampling and feature selection](theory/15_Sampling_and_Feature_Selection/README.md) | Read validation curves and test split constraints |
| 16 | [Categorical features](theory/16_Categorical_Features/README.md) | Compare native categories and one-hot encoding |
| 17 | [Evaluation and interpretation](theory/17_Model_Evaluation/README.md) | Trace one customer prediction with TreeSHAP |
| 18 | [Advanced objectives](theory/18_Advanced_Concepts/README.md) | Fit constraints, multiple targets, rankings and censored outcomes |
| 19 | [Performance](theory/19_Performance_Optimization/README.md) | Benchmark CPU and CUDA with explicit timing boundaries |
| 20 | [From scratch](theory/20_From_Scratch/README.md) | Implement regression and binary Newton trees in NumPy |
| 21 | [Scikit-learn interface](theory/21_Scikit_Learn_API/README.md) | Tune, inspect and stop estimators |
| 22 | [Native API](theory/22_Native_API/README.md) | Match the wrapper, slice a booster and continue a checkpoint |
| 23 | [Applied projects](theory/23_Projects/README.md) | Run housing, fraud, churn and product ranking |
| 24 | [Production workflow](production/README.md) | Train, validate, log, reload and serve churn predictions |
| 25 | [Interview preparation](theory/interview.md) | Practice 120 questions with answers |

## Module structure

| Location | What to explore |
|---|---|
| [theory/](theory/README.md) | Numbered lessons, derivations and the 120-question interview bank |
| [from-scratch/](from-scratch/README.md) | NumPy implementation of regression and binary Newton trees |
| [sklearn/](sklearn/README.md) | Compare the estimator interface with native XGBoost, slicing and checkpoints |
| [examples/](examples/README.md) | Experiments, four projects, TreeSHAP and hardware benchmarks |
| [datasets/](datasets/README.md) | Housing, fraud and churn splits, data sources and target definitions |
| [outputs/](outputs/README.md) | Saved metrics, batch predictions and visualizations |
| [production/](production/README.md) | Churn pipeline, FastAPI, versioned models, monitoring and tests |

## Examples and visualizations

From the activated XGBoost directory run

```powershell
python examples/splits.py
python examples/experiments.py
python examples/advanced.py
python examples/benchmark.py
python sklearn/apis.py
```

Add `--cuda` to the benchmark command to include GPU training. The CPU-only command replaces [the benchmark snapshot](outputs/benchmark.json) with CPU measurements. The Wine comparison deliberately exercises deprecated gblinear. The DART example uses dropout options on gbtree for the tested release.

### Project results

| Project | Measured result | What to inspect |
|---|---|---|
| Housing | MAE fell from 6.48 to 4.49 lakh | [Grid search and worst error](outputs/projects.json) |
| Fraud | Both thresholds caught 2/3 positives. The selected threshold raised two false alarms versus one | [Training precision and recall](outputs/visualizations/fraud.png) |
| Churn | Tuned log loss .511 versus native baseline .505 | [Model contributions](outputs/importance.json) and [batch output](outputs/batch.csv) |
| Ranking | rank:ndcg scored .883 NDCG@3 across 20 unseen queries | [Group construction and evaluation](examples/projects.py) |

Housing uses educational prices. Fraud and churn use synthetic fixtures. Product queries are generated with a fixed seed. Iris, Wine and Diabetes provide real-data exercises. These results illustrate how to evaluate a model. They do not establish suitability for real customer decisions. The API is local and the tuned churn candidate would require independent validation before release.

![Churn model SHAP summary, dependence and individual prediction](outputs/visualizations/shap.png)

## Production and testing

A [versioned example bundle](production/models/churn-xgb-v1/manifest.json) is included. Retraining the same version replaces its files. The following commands work from the activated XGBoost directory.

```powershell
Push-Location production
python -m src.train
python -m src.evaluate
python -m src.predict
python -m pytest -q
Pop-Location
python examples/projects.py
python examples/explain.py
```

[Launch the FastAPI service](production/README.md) for local scoring. That guide includes a PowerShell request, schema, monitoring and rollback instructions. The test suite checks the scratch math, native and wrapper parity, model integrity, batch inference and HTTP validation.

## Interview preparation

Open [Interview traps](INTERVIEW_TRAPS.md) for five questions with worked answers and follow-ups. Try this one first.

> Why can a four-row dataset fail to split despite perfect separation?

Continue with the [module interview questions](theory/interview.md).

## References

- [Chen and Guestrin, XGBoost. A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754) introduces the objective, sparsity-aware construction, weighted quantile summaries and system design.
- [Official XGBoost documentation](https://xgboost.readthedocs.io/en/stable/) and [Python API](https://xgboost.readthedocs.io/en/stable/python/python_api.html) cover installation and estimator interfaces.
- [Parameters](https://xgboost.readthedocs.io/en/stable/parameter.html), [tree methods](https://xgboost.readthedocs.io/en/stable/treemethod.html) and [dropout](https://xgboost.readthedocs.io/en/stable/tutorials/dart.html) explain version-dependent behavior.
- [Categorical data](https://xgboost.readthedocs.io/en/stable/tutorials/categorical.html), [ranking](https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html) and [model IO](https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html) support the projects.
- [Official GitHub repository](https://github.com/dmlc/xgboost) contains source, tests and examples.

[Back to the repository](../../README.md) · [Back to quick start](#quick-start)
