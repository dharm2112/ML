# Gradient Boosting

Build a sequence of small trees and watch each one correct the predictions of the preceding ensemble.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

Use Python 3.12 in a virtual environment. Start at the repository root.

```bash
cd Supervised-Learning/Gradient-Boosting
python -m pip install -r production/requirements.txt
python examples/stages.py
```

Run the remaining commands from `Supervised-Learning/Gradient-Boosting`.

Check that the three mean squared errors are approximately 0.170, 0.070 and 0.035. Then [work through the voting exercise](theory/02_Ensemble_Learning/README.md). Prior reading includes [Decision Trees](../Decision-Tree/README.md), [Random Forest](../Random-Forest/README.md) and [Naive Bayes](../Naive-Bayes/README.md).

## Core idea

**Start with [Lesson 1](theory/01_Introduction/README.md).** Imagine four houses selling for 2, 4, 8 and 10 units. The first estimate is 6 for every house. A tree sees errors of −4, −2, 2 and 4. A split in the middle gives corrections of −3 and 3. Taking half a step produces estimates of 4.5 and 7.5. The next tree receives a different problem.

![Three rounds of independent fits and sequential corrections](outputs/visualizations/stages.png)

Read across each row. The top averages independent bootstrap fits. The middle shows the changing target of each new tree. The bottom is the updated ensemble.

## Learning path

Follow lessons 1–20 in [theory](theory/README.md), then train the churn service and practice interview questions. Related lessons share experiments so you can follow the same data through several steps.

| # | Lesson | What you will practice |
|---:|---|---|
| 1 | [Introduction](theory/01_Introduction/README.md) | Read a sequence of three corrections |
| 2 | [Ensemble learning](theory/02_Ensemble_Learning/README.md) | Compare bootstrap averages, votes and stacking |
| 3 | [Gradient descent](theory/03_Gradient_Descent_Fundamentals/README.md) | Minimize a one-parameter objective |
| 4 | [Loss functions](theory/04_Loss_Functions/README.md) | Derive and plot regression and classification losses |
| 5 | [Residuals and pseudo-residuals](theory/05_Residuals_and_Pseudo_Residuals/README.md) | Trace signed errors and gradients |
| 6 | [Mathematical foundation](theory/06_Mathematical_Foundation/README.md) | Derive functional descent, line search and leaf values |
| 7 | [Regression](theory/07_Gradient_Boosting_Regression/README.md) | Work through two complete stumps |
| 8 | [Classification](theory/08_Gradient_Boosting_Classification/README.md) | Update logits and extend to softmax |
| 9 | [Base learners](theory/09_Base_Learners/README.md) | Calculate CART split gains |
| 10 | [Learning rate and estimators](theory/10_Learning_Rate_and_Estimators/README.md) | Read validation curves and stop training |
| 11 | [Regularization](theory/11_Regularization/README.md) | Diagnose a memorized training sample |
| 12 | [Stochastic gradient boosting](theory/12_Stochastic_Gradient_Boosting/README.md) | Compare row fractions and timings |
| 13 | [Hyperparameter tuning](theory/13_Hyperparameter_Tuning/README.md) | Design a leakage-safe search |
| 14 | [From scratch](theory/14_From_Scratch/README.md) | Implement the boosting loop with NumPy and CART |
| 15 | [Scikit-learn](theory/15_Scikit_Learn/README.md) | Inspect stages, warm starts and OOB diagnostics |
| 16 | [Histogram boosting](theory/16_Histogram_Gradient_Boosting/README.md) | Benchmark both tasks and verify constraints |
| 17 | [Evaluation and interpretation](theory/17_Model_Evaluation/README.md) | Compare five models and explain errors |
| 18 | [Advanced concepts](theory/18_Advanced_Concepts/README.md) | Connect gradients, Hessians and regularized splits |
| 19 | [Optimization and troubleshooting](theory/19_Optimization_and_Troubleshooting/README.md) | Debug convergence, memory use and latency |
| 20 | [Projects](theory/20_Projects/README.md) | House prices, fraud and customer churn |
| 21 | [Production](production/README.md) | Train, reload, serve and monitor the churn pipeline |
| 22 | [Interview practice](theory/interview.md) | 100 answered questions across five categories |

## Module structure

| Location | What to explore |
|---|---|
| [theory/](theory/README.md) | Numbered lessons, exercises and 100 interview questions |
| [examples/](examples/README.md) | Voting, loss curves, benchmarks, evaluation and projects |
| [from-scratch/](from-scratch/README.md) | Build the boosting loop with NumPy and decision trees |
| [sklearn/](sklearn/README.md) | Compare learning rates, depth and subsampling |
| [datasets/](datasets/README.md) | Training and test splits for housing, fraud and churn |
| [production/](production/README.md) | Churn pipeline, local API, dependencies and tests |
| [outputs/](outputs/README.md) | Six figures and three evaluation reports |

## Examples and visualizations

Run these from the Gradient-Boosting directory. All datasets are local or bundled with scikit-learn. The scripts regenerate the [figures and metrics](outputs/README.md) and the projects script trains the local churn model.

```powershell
python examples/vote.py
python examples/descent.py
python examples/losses.py
python from-scratch/boost.py
python sklearn/classic.py
python examples/benchmark.py
python examples/evaluation.py
python examples/projects.py
```

The [scratch implementation](from-scratch/boost.py) uses scikit-learn only for the base decision tree. It implements squared, absolute, quantile and binary log-loss boosting. The [classic example](sklearn/classic.py) covers multiclass Iris. The [Wine comparison](examples/evaluation.py) includes logistic regression, a tree, a forest and calibrated and uncalibrated boosting.

### Results to investigate

| Experiment | Observation | Question for review |
|---|---|---|
| [Housing](outputs/projects.json) | Test MAE decreased from 5.50 to 5.03 lakh | Which three properties contributed the biggest errors? |
| [Fraud](theory/20_Projects/README.md) | Lowering the threshold caught 1 of 3 frauds and raised 1 false alarm | How stable can recall be with this few positives? |
| [Churn](production/models/churn-gb-v1.json) | Log loss fell from 0.533 to 0.493 | Which feature mattered most when shuffled? |
| [Wine](outputs/wine.json) | Logistic regression correctly classified 44/45 rows, boosting 43/45 | What does log loss reveal beyond accuracy? |
| [Histogram benchmark](outputs/benchmark.json) | Regression R² was about 0.82 for both implementations | What changed in runtime and traced memory? |

These snapshots used Python 3.12.10 and scikit-learn 1.4.2. Dependencies in [requirements.txt](production/requirements.txt) are minimum versions. Runtime and scores can vary. Housing is educational data. Fraud and churn use synthetic fixtures. The [HTTP service](production/README.md) is a local exercise. Retrain its ignored joblib bundle before starting the service on a fresh checkout.

## Production and testing

The [churn service guide](production/README.md) covers local HTTP prediction, validation and monitoring. Run the tests from the module directory. The service commands run inside `production`.

```bash
python -m pytest -q
cd production
python -m churn.train
python -m churn.predict
cd ..
```

## Interview preparation

Open [Interview traps](INTERVIEW_TRAPS.md) for five questions with worked answers and follow-ups. Try this one first.

> Can the tree fit one target but output a different value in its leaf?

Continue with the [module interview questions](theory/interview.md).

## References

### Boosting algorithms and references

Study **Gradient Boosting → AdaBoost → XGBoost → LightGBM → CatBoost** in that order. This module implements classic and histogram gradient boosting. The other families below are references for further study. Some entries describe training options or task-specific objectives within a library.

| Algorithm or method | Main idea | When to investigate it |
|---|---|---|
| [Gradient Boosting Machine, GBM or GBDT](https://doi.org/10.1214/aos/1013203451) | Approximate negative loss gradients with stage-wise functions | Learn the general framework and compare loss functions |
| [Stochastic Gradient Boosting](https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_regularization.html) | Fit on a new subset of rows each stage | Test variance and runtime trade-offs |
| [Histogram Gradient Boosting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html) | Aggregate statistics into feature bins | Larger tables, missing values and constrained models |
| [AdaBoost and SAMME](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) | Reweight difficult examples and combine classifier votes | Understand adaptive weighting and multiclass voting |
| [AdaBoost.R2](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostRegressor.html) | Adapt weights according to regression errors | Compare adaptive regression with residual fitting |
| [XGBoost](https://xgboost.readthedocs.io/en/stable/parameter.html) | Use gradient and curvature statistics with explicit regularization | Tune leaf penalties, sampling and tree construction |
| [LightGBM](https://lightgbm.readthedocs.io/en/latest/Features.html) | Combine histograms with best-first leaf growth | Explore throughput and control leaf count |
| [CatBoost](https://catboost.ai/docs/en/concepts/algorithm-main-stages) | Learn from categorical features with options for [ordered boosting](https://catboost.ai/docs/en/references/training-parameters/common) | Compare mixed categorical and numerical tables |
| [DART](https://xgboost.readthedocs.io/en/stable/tutorials/dart.html) | Temporarily drop earlier trees and rescale contributions | Explore an alternative regularizer |
| [GOSS](https://lightgbm.readthedocs.io/en/latest/Parameters.html) | Retain large gradients and sample smaller ones with adjustment | Study gradient-based row selection in LightGBM |
| [LambdaMART](https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html) | Boost trees on ranking signals within query groups | Rank search or recommendation results |
| [NGBoost](https://proceedings.mlr.press/v119/duan20a.html) | Use natural gradients to estimate distribution parameters | Predict uncertainty as well as a central value |
| [Explainable Boosting Machine](https://interpret.ml/docs/ebm.html) | Cycle through additive feature functions and selected interactions | Inspect learned feature shapes |

#### Research and API reading

1. [Friedman, Greedy Function Approximation. A Gradient Boosting Machine (2001)](https://doi.org/10.1214/aos/1013203451) for functional descent and loss-specific updates.
2. [Scikit-learn ensemble learning guide](https://scikit-learn.org/stable/modules/ensemble.html) for comparisons with forests, voting and stacking.
3. [GradientBoostingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html) and [GradientBoostingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html) for classic APIs.
4. [Gradient boosting regression example](https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_regression.html) for staged error and feature importance.
5. [Regularization example](https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_regularization.html) for shrinkage and subsampling.
6. [Histogram classifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html) and [histogram regressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html) for categorical, missing-value and constraint handling.

[Back to the repository](../../README.md) · [Back to quick start](#quick-start)
