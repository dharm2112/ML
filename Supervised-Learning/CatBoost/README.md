# CatBoost · Categorical Boosting

Follow a student's city through an ordered target statistic, build a symmetric tree in NumPy and trace a churn prediction back to its feature contributions.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

Start at the repository root in PowerShell with Python 3.12. Skip creation if you already have an environment.

```powershell
Set-Location Supervised-Learning/CatBoost
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r production/requirements.txt
python from-scratch/ordered.py
```

Expect prefix values [0.5, 0.5, 0.75, 0.5]. Explain why a future Ahmedabad row gets 0.625 using [lesson 2](theory/02_Mathematical_Intuition/README.md). Keep CatBoost as the working directory. If activation is unavailable, substitute `.\.venv\Scripts\python.exe` for `python`.

## Core idea

If a city appears only once, its full-data placement rate reveals that student's label. A prefix statistic looks only at earlier matches. Ordered boosting tackles a related problem by using earlier examples to form the prediction behind a training gradient. A symmetric tree then applies one shared split per level.

| Model | What to compare with CatBoost |
|---|---|
| [Gradient Boosting](../Gradient-Boosting/README.md) | Start with additive gradient steps. CatBoost adds native category transformations and an ordered training option. |
| [AdaBoost](../AdaBoost/README.md) | Classical AdaBoost reweights mistakes and votes. CatBoost adds corrections to raw scores. |
| [XGBoost](../XGBoost/README.md) | Compare regularized splits and native category handling against ordered CTRs and symmetric trees. |
| [LightGBM](../LightGBM/README.md) | Compare leaf-wise expansion and category partitions with a shared test at each depth. |
| [Random Forest](../Random-Forest/README.md) | Forest trees can train independently. Boosting rounds depend on earlier scores. |

## Learning path

Review [LightGBM](../LightGBM/README.md), then follow these lessons in order.

| # | Lesson | What you will practice |
|---:|---|---|
| 1 | [Introduction](theory/01_Introduction/README.md) | Explain why category handling affects generalization |
| 2 | [Mathematical Intuition](theory/02_Mathematical_Intuition/README.md) | Derive gradients, smoothed statistics and leaf values |
| 3 | [Internal Working](theory/03_Internal_Working/README.md) | Trace a permutation and symmetric tree |
| 4 | [From Scratch](theory/04_From_Scratch/README.md) | Implement the prefix encoder and tree loop |
| 5 | [Classification](theory/05_Classification/README.md) | Train binary and multiclass classifiers |
| 6 | [Regression](theory/06_Regression/README.md) | Engineer features and measure housing errors |
| 7 | [Hyperparameter Tuning](theory/07_Hyperparameter_Tuning/README.md) | Select tree count and compare three searches |
| 8 | [Evaluation](theory/08_Evaluation/README.md) | Explain errors and feature contributions |
| 9 | [Advanced Concepts](theory/09_Advanced_Concepts/README.md) | Separate the effects of ordering, encoding and hardware |
| 10 | [Projects](theory/10_Projects/README.md) | Review three applied projects and a ranking exercise |
| 11 | [Production](theory/11_Production/README.md) | Serve and monitor a versioned model |
| 12 | [Interview Questions](theory/12_Interview_Questions/README.md) | Defend a model choice with evidence |

## Module structure

| Location | What to explore |
|---|---|
| [theory/](theory/README.md) | 12 lessons with calculations and practice |
| [from-scratch/](from-scratch/README.md) | NumPy prefix encoder and symmetric trees |
| [sklearn/](sklearn/README.md) | Estimator APIs, ranking and three searches |
| [examples/](examples/README.md) | Custom objectives, plots and benchmark |
| [datasets/](datasets/README.md) | Six CSV files and data origins |
| [outputs/](outputs/README.md) | Measured reports and figures |
| [production/](production/README.md) | Training, batch prediction, FastAPI and tests |

## Examples and visualizations

```powershell
python examples/advanced.py
python sklearn/projects.py
python sklearn/tune.py
python production/churn.py
python examples/plots.py
```

![Churn learning curves and SHAP importance](outputs/visualizations/learning.png)

The pilot selected 53 trees. At threshold 0.5 the final model caught 12 of 31 churn cases. Use [the evaluation lesson](theory/08_Evaluation/README.md) to interpret the missed cases and [the project guide](theory/10_Projects/README.md) to compare fraud thresholds and housing errors.

For the six-model CPU benchmark, run these after training churn.

```powershell
python -m pip install -r production/benchmark.txt
python examples/benchmark.py
```

## Production and testing

```powershell
python production/churn.py
python production/predict.py
python -m pytest -q
python -m uvicorn api:app --app-dir production --host 127.0.0.1 --port 8000
```

The first command creates a local model. Stop the server with Ctrl+C. The [service guide](production/README.md) includes a request example, validation limits and monitoring checks.

## Interview preparation

Answer [20 interview questions](theory/12_Interview_Questions/README.md) and check the [five interview traps](INTERVIEW_TRAPS.md). Start by explaining why ordered target statistics and ordered boosting can be used separately.

## References

- [Prokhorenkova et al., CatBoost, Unbiased Boosting with Categorical Features](https://papers.neurips.cc/paper/7898-catboost-unbiased-boosting-with-categorical-features.pdf)
- [Categorical features](https://catboost.ai/docs/en/features/categorical-features) · [Fighting prediction shift](https://catboost.ai/docs/en/concepts/algorithm-main-stages_fighting-biases)
- [Training parameters](https://catboost.ai/docs/en/references/training-parameters/common) · [Feature importance](https://catboost.ai/docs/en/concepts/fstr) · [Python examples](https://catboost.ai/docs/en/concepts/python-usages-examples)
- [Back to supervised learning](../README.md)
