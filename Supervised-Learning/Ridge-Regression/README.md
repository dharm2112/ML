# Ridge Regression (L2 Regularization)

Predict house prices with correlated features and track how L2 regularization changes their coefficients.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

Use Python 3.12 in a virtual environment. Start at the repository root.

```bash
cd Supervised-Learning/Ridge-Regression
python -m pip install -r production/requirements.txt matplotlib
python examples/basic_example.py
```

Run the remaining commands from `Supervised-Learning/Ridge-Regression`.

## Core idea

Ordinary least squares can assign unstable coefficients to correlated features such as area, bedrooms and bathrooms. Ridge adds an L2 penalty to shrink the coefficients while leaving the intercept unpenalized.

$$J(\beta)=\text{MSE}+\alpha\sum_{j=1}^{p}\beta_j^2$$

The scratch implementation uses the mean squared error above. Scikit-learn Ridge uses the sum of squared errors. For the same unweighted training rows and scaling, multiply the scratch penalty by the number of rows to obtain the matching scikit-learn `alpha`.

## Learning path

Start with [theory](theory/concepts.md), then compare the [from-scratch implementation](from-scratch/README.md) with the [scikit-learn implementation](sklearn/README.md).

This module provides three complementary implementations:

- **From Scratch** ([`from-scratch/`](from-scratch/)): Implement Ridge Regression using pure Python and NumPy via both **Closed-Form Normal Equation** ($(X^TX + \lambda I)^{-1}X^Ty$) and **Batch Gradient Descent** with feature standardization and unpenalized intercept.
- **Scikit-learn** ([`sklearn/`](sklearn/)): Compare OLS (`LinearRegression`) vs. `Ridge` across multiple `alpha` values, inspect coefficient shrinkage, and tune `alpha` with `GridSearchCV` + `Pipeline`.
- **Production-Oriented** ([`production/`](production/)): Modular `Pipeline` (`StandardScaler` -> `Ridge`), centralized config, input validation, `GridSearchCV` tuning, artifact serialization, and `pytest` test suite.

## Module structure

| Location | What to explore |
|---|---|
| [theory/](theory/) | Complete notes on overfitting, L2 math, scaling, CV, and interview Q&A |
| [from-scratch/](from-scratch/) | NumPy implementation (Closed-form Ridge & Gradient Descent) |
| [sklearn/](sklearn/) | Scikit-learn Ridge, alpha sweep, and `GridSearchCV` pipeline |
| [examples/](examples/) | Minimal runnable beginner scripts |
| [datasets/](datasets/) | House Price Prediction train, test, and sample inference CSVs |
| [outputs/](outputs/) | Evaluation metrics, predictions, and visualization plots |
| [production/](production/) | Modular ML `Pipeline` project with `pytest` tests and serialized bundle |

## Examples and visualizations

```bash
python from-scratch/ridge_regression.py
python sklearn/ridge_regression.py
python examples/alpha_comparison.py
python outputs/visualizations/generate_plots.py
```

Compare the coefficient paths with [cross-validation RMSE](outputs/visualizations/ridge_cv_rmse.png). Look for a penalty that reduces validation error while retaining useful signal.

![Ridge coefficient path](outputs/visualizations/ridge_coefficient_path.png)

### Troubleshooting

1. **Forgetting to scale features**: Because Ridge penalizes $\sum \beta_j^2$, unscaled features with different units (e.g., `area` in thousands vs. `bedrooms` in single digits) receive uneven penalties. Always standardize with `StandardScaler` inside a `Pipeline`.
2. **Data leakage during scaling**: Never fit `StandardScaler` on the full dataset before splitting. Fit only on training data (`Pipeline` handles this automatically).
3. **Penalizing the intercept**: The bias term $\beta_0$ should not be penalized; only feature weights $\beta_1, \dots, \beta_p$ are regularized.
4. **Setting `alpha` too high**: Excessive regularization causes underfitting (high training and test error). Use `GridSearchCV` to select `alpha`.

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

> Why can identical alpha values produce different scratch and sklearn fits?

Continue with the [module interview questions](theory/concepts.md#7-interview-qa).

## References

- [Ridge objective and solvers](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)
- [Regularization in linear models](https://scikit-learn.org/stable/modules/linear_model.html)

[Back to the repository](../../README.md) · [Back to quick start](#quick-start)
