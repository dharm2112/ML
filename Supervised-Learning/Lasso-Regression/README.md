# Lasso Regression (L1 Regularization)

Fit a house price model and inspect which coefficients reach zero as the L1 penalty grows.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

Use Python 3.12 in a virtual environment. Start at the repository root.

```bash
cd Supervised-Learning/Lasso-Regression
python -m pip install -r production/requirements.txt matplotlib
python examples/basic_example.py
```

Run the remaining commands from `Supervised-Learning/Lasso-Regression`.

## Core idea

Lasso stands for Least Absolute Shrinkage and Selection Operator. It adds an L1 penalty to the squared-error objective.

$$J(\beta)=\frac{1}{2}\text{MSE}+\alpha\sum_{j=1}^{p}|\beta_j|$$

Increasing `alpha` can set coefficients exactly to zero. Compare the selected housing features across folds, especially when several columns describe similar aspects of a property.

## Learning path

Start with [theory](theory/concepts.md), then compare the [from-scratch implementation](from-scratch/README.md) with the [scikit-learn implementation](sklearn/README.md).

This module provides three complementary implementations:

- **From Scratch** ([`from-scratch/`](from-scratch/)): Implement Lasso Regression using pure Python and NumPy via **Coordinate Descent with Soft-Thresholding** and feature standardization.
- **Scikit-learn** ([`sklearn/`](sklearn/)): Compare OLS (`LinearRegression`) vs. `Lasso` across multiple `alpha` values, inspect zeroed-out coefficients, and tune `alpha` with `GridSearchCV` + `Pipeline`.
- **Production-Oriented** ([`production/`](production/)): Modular `Pipeline` (`StandardScaler` -> `Lasso`), centralized config, input validation, `GridSearchCV` tuning, artifact serialization, and `pytest` test suite.

## Module structure

| Location | What to explore |
|---|---|
| [theory/](theory/) | Complete notes on L1 math, sparsity geometry, feature selection, and interview Q&A |
| [from-scratch/](from-scratch/) | NumPy Coordinate Descent implementation with soft-thresholding |
| [sklearn/](sklearn/) | Scikit-learn Lasso, alpha sweep, and `GridSearchCV` pipeline |
| [examples/](examples/) | Minimal runnable beginner scripts |
| [datasets/](datasets/) | House Price Prediction train, test, and sample inference CSVs |
| [outputs/](outputs/) | Evaluation metrics, predictions, and visualization plots |
| [production/](production/) | Modular ML `Pipeline` project with `pytest` tests and serialized bundle |

## Examples and visualizations

```bash
python from-scratch/lasso_regression.py
python sklearn/lasso_regression.py
python examples/feature_selection.py
python outputs/visualizations/generate_plots.py
```

Compare the paths with [cross-validation RMSE](outputs/visualizations/lasso_cv_rmse.png). When two predictors carry similar information, a zero coefficient alone tells you little about whether the feature is useful.

![Lasso coefficient path](outputs/visualizations/lasso_coefficient_path.png)

## Production and testing

Follow the [production guide](production/README.md) for configuration and input requirements. Train the model before evaluation and prediction.

```bash
cd production
python -m src.train
python -m src.evaluate
python -m src.predict
python -m pytest -q
cd ..
```

## Interview preparation

Open [Interview traps](INTERVIEW_TRAPS.md) for five questions with worked answers and follow-ups. Try this one first.

> What precisely makes a Lasso coefficient zero?

## References

- [Lasso objective and coordinate descent](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html)
- [Feature selection inside validation folds](https://scikit-learn.org/stable/common_pitfalls.html)

[Back to the repository](../../README.md) · [Back to quick start](#quick-start)
