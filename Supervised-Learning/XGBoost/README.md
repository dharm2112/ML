# XGBoost · Extreme Gradient Boosting

Derive split gain, build regularized trees in NumPy and trace a churn prediction back to individual feature contributions.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

The examples use Python 3.12 and XGBoost 3.4.1. Run from the repository root in PowerShell. This environment belongs to the XGBoost folder. If it already exists, skip creation.

```powershell
Set-Location Supervised-Learning/XGBoost
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python 01_Introduction/compare.py
python 20_From_Scratch/newton.py
```

If activation is unavailable, replace `python` with `.\.venv\Scripts\python.exe` after creating the environment. The datasets are included or bundled with scikit-learn. A GPU is optional.

**First checkpoint** — The four-row example should print gains 6, 12 and 6, then updated predictions [5, 5, 7, 7]. Read [the derivation](07_Leaf_Weights_and_Split_Gain/lesson.md) beside [the implementation](20_From_Scratch/newton.py). Only NumPy and Python’s standard library are used to construct these trees.

## Core idea

Start with [one dataset and three models](01_Introduction/lesson.md). Then build a tree by hand, check your arithmetic with NumPy and trace a deployed prediction back to its individual contributions. This module follows [Gradient Boosting](../Gradient-Boosting/README.md).

![One, five and thirty trees on the same held-out examples](outputs/stages.png)

## Learning path

| # | Lesson | Exercise |
|---:|---|---|
| 1 | [Introduction](01_Introduction/lesson.md) | Inspect three ensembles on one held-out curve |
| 2 | [Gradient boosting revision](02_Gradient_Boosting_Revision/lesson.md) | Calculate the first residual update |
| 3 | [Mathematical foundation](03_Mathematical_Foundation/lesson.md) | Derive the second-order objective |
| 4 | [Tree structure](04_Tree_Structure/lesson.md) | Route an observation using a real tree dump |
| 5 | [Regularization](05_Regularization/lesson.md) | Cost a tree with L1, L2 and gamma |
| 6 | [Gradients and Hessians](06_Gradient_and_Hessian/lesson.md) | Check regression, binary and multiclass derivatives |
| 7 | [Leaf weights and split gain](07_Leaf_Weights_and_Split_Gain/lesson.md) | Calculate all three candidate gains by hand |
| 8 | [Tree construction](08_Tree_Construction/lesson.md) | Compare exact, approximate and histogram search |
| 9 | [Sparse data and missing values](09_Sparsity_Aware_and_Missing_Values/lesson.md) | Learn default branches and contrast imputation |
| 10 | [Quantile sketches and histograms](10_Quantile_Sketch_and_Histogram/lesson.md) | Build weighted bins and subtract histograms |
| 11 | [Regression](11_XGBoost_Regression/lesson.md) | Compare five loss functions |
| 12 | [Classification](12_XGBoost_Classification/lesson.md) | Convert scores to probabilities and compare multiclass strategies |
| 13 | [Hyperparameters](13_Hyperparameters/lesson.md) | Use the 32-parameter guide |
| 14 | [Booster types](14_Booster_Types/lesson.md) | Compare trees, DART dropout and the legacy linear booster |
| 15 | [Sampling and feature selection](15_Sampling_and_Feature_Selection/lesson.md) | Read validation curves and test split constraints |
| 16 | [Categorical features](16_Categorical_Features/lesson.md) | Compare native categories and one-hot encoding |
| 17 | [Evaluation and interpretation](17_Model_Evaluation/lesson.md) | Trace one customer prediction with TreeSHAP |
| 18 | [Advanced objectives](18_Advanced_Concepts/lesson.md) | Fit constraints, multiple targets, rankings and censored outcomes |
| 19 | [Performance](19_Performance_Optimization/lesson.md) | Benchmark CPU and CUDA with explicit timing boundaries |
| 20 | [From scratch](20_From_Scratch/lesson.md) | Implement regression and binary Newton trees in NumPy |
| 21 | [Scikit-learn interface](21_Scikit_Learn_API/lesson.md) | Tune, inspect and stop estimators |
| 22 | [Native API](22_Native_API/lesson.md) | Match the wrapper, slice a booster and continue a checkpoint |
| 23 | [Applied projects](23_Projects/lesson.md) | Run housing, fraud, churn and product ranking |
| 24 | [Production workflow](24_Production/README.md) | Train, validate, log, reload and serve churn predictions |
| 25 | [Interview preparation](25_Interview_Questions/lesson.md) | Practice 120 questions with answers |

## Module structure

| Location | What to explore |
|---|---|
| [Lessons 01–07](01_Introduction/) | Model comparisons, derivatives and split gain |
| [Lessons 08–13](08_Tree_Construction/) | Tree construction, missing values, objectives and parameters |
| [Lessons 14–19](14_Booster_Types/) | Boosters, sampling, categories, interpretation and performance |
| [Lessons 20–22](20_From_Scratch/) | NumPy trees, scikit-learn and native APIs |
| [Lessons 23–25](23_Projects/) | Applied projects, FastAPI and interview practice |
| [outputs/](outputs/) | Generated figures and evaluation reports |

## Examples and visualizations

From the activated XGBoost directory run

```powershell
python 10_Quantile_Sketch_and_Histogram/splits.py
python 15_Sampling_and_Feature_Selection/experiments.py
python 18_Advanced_Concepts/advanced.py
python 19_Performance_Optimization/benchmark.py
python 22_Native_API/apis.py
```

Add `--cuda` to the benchmark command to include GPU training. The CPU-only command replaces [the benchmark snapshot](outputs/benchmark.json) with CPU measurements. The Wine comparison deliberately exercises deprecated gblinear. The DART example uses dropout options on gbtree for the tested release.

### Project results

| Project | Measured result | What to inspect |
|---|---|---|
| Housing | MAE fell from 6.48 to 4.49 lakh | [Grid search and worst error](outputs/projects.json) |
| Fraud | Both thresholds caught 2/3 positives. The selected threshold raised two false alarms versus one | [Training precision and recall](outputs/fraud.png) |
| Churn | Tuned log loss .511 versus native baseline .505 | [Model contributions](outputs/importance.json) and [batch output](outputs/batch.csv) |
| Ranking | rank:ndcg scored .883 NDCG@3 across 20 unseen queries | [Group construction and evaluation](23_Projects/projects.py) |

Housing uses educational prices. Fraud and churn use synthetic fixtures. Product queries are generated with a fixed seed. Iris, Wine and Diabetes provide real-data exercises. These results illustrate how to evaluate a model. They do not establish suitability for real customer decisions. The API is local and the tuned churn candidate would require independent validation before release.

![Churn model SHAP summary, dependence and individual prediction](outputs/shap.png)

## Production and testing

A [versioned example bundle](24_Production/models/churn-xgb-v1/manifest.json) is included. Retraining the same version replaces its files. The following commands work from the activated XGBoost directory.

```powershell
Push-Location 24_Production
python -m src.train
python -m src.evaluate
python -m src.predict
Pop-Location
python 23_Projects/projects.py
python 17_Model_Evaluation/explain.py
python -m pytest -q
```

[Launch the FastAPI service](24_Production/README.md) for local scoring. That guide includes a PowerShell request, schema, monitoring and rollback instructions. The test suite checks the scratch math, native and wrapper parity, model integrity, batch inference and HTTP validation.

## Interview preparation

Open [Interview traps](INTERVIEW_TRAPS.md) for five questions with worked answers and follow-ups. Try this one first.

> Why can a four-row dataset fail to split despite perfect separation?

Continue with the [module interview questions](25_Interview_Questions/lesson.md).

## References

- [Chen and Guestrin, XGBoost. A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754) introduces the objective, sparsity-aware construction, weighted quantile summaries and system design.
- [Official XGBoost documentation](https://xgboost.readthedocs.io/en/stable/) and [Python API](https://xgboost.readthedocs.io/en/stable/python/python_api.html) cover installation and estimator interfaces.
- [Parameters](https://xgboost.readthedocs.io/en/stable/parameter.html), [tree methods](https://xgboost.readthedocs.io/en/stable/treemethod.html) and [dropout](https://xgboost.readthedocs.io/en/stable/tutorials/dart.html) explain version-dependent behavior.
- [Categorical data](https://xgboost.readthedocs.io/en/stable/tutorials/categorical.html), [ranking](https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html) and [model IO](https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html) support the projects.
- [Official GitHub repository](https://github.com/dmlc/xgboost) contains source, tests and examples.

[Back to the repository](../../README.md) · [Back to quick start](#quick-start)
