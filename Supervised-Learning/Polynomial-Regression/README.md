# Polynomial Regression

Predict salary from years of experience and see how polynomial degree changes a fitted curve.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

Use Python 3.12 in a virtual environment. Start at the repository root.

```bash
cd Supervised-Learning/Polynomial-Regression
python -m pip install -r production/requirements.txt
python examples/basic_example.py
```

Run the remaining commands from `Supervised-Learning/Polynomial-Regression`.

## Core idea

Polynomial Regression is a supervised machine learning algorithm used to predict continuous numerical values when the relationship between input features and the target variable is **non-linear (curved)**.

It works by transforming input features into polynomial features ($x, x^2, x^3, \dots$) and fitting a linear model in that expanded feature space.

Suppose we want to predict an employee's salary based on years of experience:

| Experience (Years) | Salary |
| :--- | :--- |
| 1 | 20,000 |
| 2 | 25,000 |
| 3 | 40,000 |
| 4 | 65,000 |
| 5 | 100,000 |

Salary does not grow at a constant linear rate—it accelerates with experience. Polynomial Regression (degree 2) captures this curve cleanly.

For a single input feature with degree $d$:

$$\hat{y} = \beta_0 + \beta_1 x + \beta_2 x^2 + \cdots + \beta_d x^d$$

Where:
- $x$: Input feature
- $\hat{y}$: Predicted value
- $\beta_0$: Intercept (bias)
- $\beta_1, \dots, \beta_d$: Learned coefficients
- $d$: Polynomial degree controlling curve complexity

See [theory/concepts.md](theory/concepts.md) for full derivations, feature scaling rationale, interaction terms, bias-variance trade-off, interview Q&A, and quiz answers.

## Learning path

Start with [theory](theory/concepts.md), then compare the [from-scratch implementation](from-scratch/README.md) with the [scikit-learn implementation](sklearn/README.md).

This module provides three complementary implementations:

- **From Scratch** ([`from-scratch/`](from-scratch/)): Implement polynomial feature expansion, feature standardization, Batch Gradient Descent, and regularized Normal Equation using only Python and NumPy.
- **Scikit-learn** ([`sklearn/`](sklearn/)): Compare degrees 1, 2, 3, 4, and 10 on train/test splits, inspect underfitting vs. overfitting, and select degrees with cross-validation.
- **Production-Oriented** ([`production/`](production/)): Modular `Pipeline` (`PolynomialFeatures` -> `StandardScaler` -> `Ridge`), centralized config, input validation, artifact serialization, and `pytest` test suite.

## Module structure

| Location | What to explore |
|---|---|
| [theory/](theory/) | Complete learning notes, math, interview Q&A, and quiz |
| [from-scratch/](from-scratch/) | NumPy implementation (feature expansion, GD, and closed-form Ridge) |
| [sklearn/](sklearn/) | Scikit-learn degree comparison and cross-validation scripts |
| [examples/](examples/) | Minimal runnable beginner scripts |
| [datasets/](datasets/) | Employee Salary training, testing, and sample inference CSVs |
| [outputs/](outputs/) | Evaluation metrics, predictions, and visualization plots |
| [production/](production/) | Modular ML `Pipeline` project with `pytest` tests and serialized bundle |

## Examples and visualizations

```bash
python from-scratch/polynomial_regression.py
python sklearn/polynomial_regression.py
python examples/degree_comparison.py
python outputs/visualizations/generate_plots.py
```

Compare the [degree sweep](outputs/visualizations/degree_comparison_overfitting.png) with [training and test errors](outputs/visualizations/train_vs_test_error.png). Which curve generalizes best?

![Linear vs polynomial](outputs/visualizations/linear_vs_polynomial.png)

### Troubleshooting

1. **Exploding gradients or `nan` weights in high degrees**:
   - **Cause**: Unscaled powers ($x^4, x^5$) span vastly different magnitudes.
   - **Fix**: Standardize polynomial features (`StandardScaler`) before fitting.
2. **Fitting `PolynomialFeatures` on test data**:
   - **Cause**: Calling `fit_transform()` on `X_test` instead of `transform()`.
   - **Fix**: Wrap preprocessing and modeling in a Scikit-learn `Pipeline`.
3. **Overfitting with high polynomial degrees**:
   - **Cause**: High degree ($d \ge 8$) fits noise on small datasets and fails on unseen points.
   - **Fix**: Select $d$ using cross-validation and apply `Ridge` regularization.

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

> Can higher degree increase training error?

Continue with the [module interview questions](theory/concepts.md#9-interview-questions--answers).

## References

- [Scikit-learn PolynomialFeatures Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html)
- [Scikit-learn Underfitting vs. Overfitting Example](https://scikit-learn.org/stable/auto_examples/model_selection/plot_underfitting_overfitting.html)
- [An Introduction to Statistical Learning (ISLR) — Chapter 7: Moving Beyond Linearity](https://www.statlearning.com/)

[Back to the repository](../../README.md) · [Back to quick start](#quick-start)
