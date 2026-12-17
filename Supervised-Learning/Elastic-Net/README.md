# Elastic Net Regression (L1 + L2 Regularization)

Combine L1 and L2 regularization to study feature selection and correlated predictors in house price data.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

Use Python 3.12 in a virtual environment. Start at the repository root.

```bash
cd Supervised-Learning/Elastic-Net
python -m pip install -r production/requirements.txt matplotlib
python examples/basic_example.py
```

Run the remaining commands from `Supervised-Learning/Elastic-Net`.

## Core idea

Elastic Net uses L1 to encourage zero coefficients and L2 to stabilize the weights of correlated features. With standardized predictors and an unpenalized intercept, the objective is

$$J(\beta) = \frac{1}{2}\text{MSE} + \alpha \left[ \rho \sum_{j=1}^{p} |\beta_j| + \frac{1 - \rho}{2} \sum_{j=1}^{p} \beta_j^2 \right]$$

In scikit-learn, `alpha` sets the overall penalty and `l1_ratio` sets the mixture $\rho$. A ratio of 1 gives Lasso. At 0 only the squared penalty remains. Search both settings together because changing the mixture can also change the best overall strength.

## Learning path

Start with [theory](theory/concepts.md), then compare the [from-scratch implementation](from-scratch/README.md) with the [scikit-learn implementation](sklearn/README.md).

This module provides three complementary implementations—plus the full **House Price Prediction Regularization Comparison** (Linear vs. Ridge vs. Lasso vs. Elastic Net):

- **From Scratch** ([`from-scratch/`](from-scratch/)): Implement Elastic Net using pure Python and NumPy via **Coordinate Descent** combining soft-thresholding (L1) and denominator shrinkage (L2).
- **Scikit-learn** ([`sklearn/`](sklearn/)): Tune both `alpha` and `l1_ratio` using `GridSearchCV` + `Pipeline` and compare Linear, Ridge, Lasso, and Elastic Net side-by-side.
- **Production-Oriented** ([`production/`](production/)): Modular `Pipeline` (`StandardScaler` -> `ElasticNet`), centralized config, input validation, `GridSearchCV` tuning, artifact serialization, and `pytest` test suite.

## Module structure

| Location | What to explore |
|---|---|
| [theory/](theory/) | Elastic Net math, Ridge vs. Lasso vs. Elastic Net comparison, revision sheet, and quiz |
| [from-scratch/](from-scratch/) | NumPy Coordinate Descent implementation (L1 + L2) |
| [sklearn/](sklearn/) | Scikit-learn Elastic Net, `l1_ratio` sweep, and `GridSearchCV` pipeline |
| [examples/](examples/) | Minimal runnable beginner scripts & 4-model comparison |
| [datasets/](datasets/) | House Price Prediction train, test, and sample inference CSVs |
| [outputs/](outputs/) | Evaluation metrics, predictions, and comparison visualizations |
| [production/](production/) | Modular ML `Pipeline` project with `pytest` tests and serialized bundle |

## Examples and visualizations

```bash
python from-scratch/elastic_net.py
python sklearn/elastic_net.py
python examples/model_comparison.py
python outputs/visualizations/generate_plots.py
```

Trace a coefficient as the penalty changes, then compare [four regression models](outputs/visualizations/regularization_comparison.png) on the same data.

![Elastic net coefficient path](outputs/visualizations/elastic_net_coefficient_path.png)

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

> Does a mixing ratio of .5 make the two penalty costs equal?

## References

- [ElasticNet objective, mixing and solver behavior](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ElasticNet.html)
- [Ridge loss normalization](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)

[Back to the repository](../../README.md) · [Back to quick start](#quick-start)
