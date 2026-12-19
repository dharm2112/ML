# AdaBoost · Adaptive Boosting

Follow five observations through three decision stumps, implement the weighted vote in NumPy and compare six ensembles on the same data.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

Run from the repository root in PowerShell with Python 3.12. Skip environment creation if you already have one.

```powershell
Set-Location Supervised-Learning/AdaBoost
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r production/requirements.txt
python from-scratch/boost.py
```

The first stump should print error 0.2 and vote 0.6931. After three rounds the predictions are [−1, −1, +1, −1, +1]. Keep this folder as your working directory.

## Core idea

A stump misses one of five equally weighted rows. After the update that row carries half the weight. The next stump can improve the weighted error even if it still misses one row. Start with [the intuition](theory/01_Introduction/README.md) or check the [three-round calculation](theory/10_Complete_Mathematical_Dry_Run/README.md).

![Five training examples across three rounds](outputs/visualizations/weights.png)

## Learning path

Review [Decision Trees](../Decision-Tree/README.md) and [Gradient Boosting](../Gradient-Boosting/README.md) first. Follow the [six phases](theory/README.md) in order.

| # | Lesson | What you will practice |
|---:|---|---|
| 1 | [Introduction](theory/01_Introduction/README.md) | Explain adaptive learning without formulas |
| 2 | [Ensemble Learning](theory/02_Ensemble_Learning/README.md) | Compare diversity, bias and variance |
| 3 | [Decision Stumps](theory/03_Decision_Stumps/README.md) | Construct a one-split tree |
| 4 | [AdaBoost Workflow](theory/04_AdaBoost_Workflow/README.md) | Trace fitting and prediction |
| 5 | [Mathematical Foundations](theory/05_Mathematical_Foundations/README.md) | Read labels, margins and weights |
| 6 | [Weighted Error](theory/06_Weighted_Error/README.md) | Measure mistakes under a distribution |
| 7 | [Learner Weight Alpha](theory/07_Learner_Weight_Alpha/README.md) | Derive the signed vote |
| 8 | [Sample Weight Update](theory/08_Sample_Weight_Update/README.md) | Normalize every round |
| 9 | [Exponential Loss](theory/09_Exponential_Loss/README.md) | Connect stagewise fitting to weighted error |
| 10 | [Complete Mathematical Dry Run](theory/10_Complete_Mathematical_Dry_Run/README.md) | Reproduce three rounds by hand |
| 11 | [Decision Stump Selection](theory/11_Decision_Stump_Selection/README.md) | Compare weighted split criteria |
| 12 | [Algorithm Internals](theory/12_Algorithm_Internals/README.md) | Estimate training and prediction cost |
| 13 | [AdaBoost Variants](theory/13_AdaBoost_Variants/README.md) | Choose a variant by prediction type |
| 14 | [Multiclass AdaBoost](theory/14_Multiclass_AdaBoost/README.md) | Calculate a SAMME vote |
| 15 | [AdaBoost Regression](theory/15_AdaBoost_Regression/README.md) | Compute the AdaBoost.R2 weighted median |
| 16 | [From Scratch](theory/16_From_Scratch/README.md) | Implement discrete boosting in NumPy |
| 17 | [Scikit Learn](theory/17_Scikit_Learn/README.md) | Inspect estimators and staged predictions |
| 18 | [Advanced Implementation](theory/18_Advanced_Implementation/README.md) | Keep preprocessing inside cross-validation |
| 19 | [Hyperparameter Tuning](theory/19_Hyperparameter_Tuning/README.md) | Tune depth, leaf size, rounds and rate |
| 20 | [Model Evaluation](theory/20_Model_Evaluation/README.md) | Read a confusion matrix and two learning curves |
| 21 | [Overfitting And Limitations](theory/21_Overfitting_And_Limitations/README.md) | Diagnose noise, imbalance and excessive depth |
| 22 | [Advanced Theory](theory/22_Advanced_Theory/README.md) | Bound training error using margins |
| 23 | [Projects](theory/23_Projects/README.md) | Compare four end-to-end experiments |
| 24 | [Production And Interviews](theory/24_Production_And_Interviews/README.md) | Validate a batch and defend the model |

## Module structure

| Location | What to explore |
|---|---|
| [theory/](theory/README.md) | 24 lessons and interview practice |
| [from-scratch/](from-scratch/README.md) | Exhaustive NumPy stump search |
| [sklearn/](sklearn/README.md) | Digits and housing |
| [examples/](examples/README.md) | Learning curves and six-model comparison |
| [datasets/](datasets/README.md) | Data sources and reproducible splits |
| [outputs/](outputs/README.md) | Figures and measured results |
| [production/](production/README.md) | Training, batch inference and tests |

## Examples and visualizations

```powershell
python sklearn/projects.py
python examples/curves.py
python -m pip install -r production/benchmark.txt
python examples/benchmark.py
```

Only the final benchmark needs XGBoost, LightGBM and CatBoost. Compare [the four projects](theory/23_Projects/README.md) with the [saved metrics](outputs/README.md).

![Training and validation accuracy](outputs/visualizations/curves.png)

## Production and testing

```powershell
python production/train.py
python production/predict.py
python -m pytest -q
```

The [batch pipeline](production/README.md) uses simulated approvals for teaching. Keep it out of real lending decisions.

## Interview preparation

Start with [five interview traps](INTERVIEW_TRAPS.md), then try the [theory, math, coding and scenario questions](theory/interview.md).

## References

- [Freund and Schapire, A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting](https://doi.org/10.1006/jcss.1997.1504)
- [Zhu et al., Multi-class AdaBoost](https://doi.org/10.4310/SII.2009.v2.n3.a8)
- [AdaBoostClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) · [AdaBoostRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostRegressor.html)
- [Supervised learning guide](../README.md) · [Next model, XGBoost](../XGBoost/README.md)
