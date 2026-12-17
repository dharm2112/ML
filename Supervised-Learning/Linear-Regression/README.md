# Linear Regression

Predict an exam score from study hours, then compare a hand calculation with a fitted line.

[Quick start](#quick-start) · [Core idea](#core-idea) · [Learning path](#learning-path) · [Module structure](#module-structure) · [Examples and visualizations](#examples-and-visualizations) · [Production and testing](#production-and-testing) · [Interview preparation](#interview-preparation) · [References](#references)

## Quick start

Use Python 3.12 in a virtual environment. Start at the repository root.

```bash
cd Supervised-Learning/Linear-Regression
python -m pip install -r production/requirements.txt matplotlib
python examples/basic_example.py
```

Run the remaining commands from `Supervised-Learning/Linear-Regression`.

## Core idea

Linear regression fits a line or a hyperplane by minimizing the sum of squared differences between predicted and observed values.

Consider this illustrative dataset. The runnable example below uses a separate, noiseless training set.

| Study Hours | Exam Score |
| :--- | :--- |
| 1 | 35 |
| 2 | 40 |
| 3 | 50 |
| 4 | 55 |
| 5 | 65 |

With one feature, the fitted line takes this form.

$$\hat{y} = b_0 + b_1 x$$

Where:

- $x$: Input feature
- $\hat{y}$: Predicted value
- $b_0$: Intercept
- $b_1$: Slope or coefficient

For multiple input features:

$$\hat{y} = b_0 + b_1 x_1 + b_2 x_2 + \cdots + b_n x_n$$

The model learns coefficients that minimize the prediction error. See [theory/concepts.md](theory/concepts.md) for the full derivation, Gradient Descent equations, closed-form OLS solution, assumptions, and trade-offs.

## Learning path

Start with [theory](theory/concepts.md), then compare the [from-scratch implementation](from-scratch/README.md) with the [scikit-learn implementation](sklearn/README.md).

This module provides three different implementations:

- **From Scratch** ([`from-scratch/`](from-scratch/)): Understand and implement Linear Regression using Python and NumPy without using a ready-made regression estimator.
- **Scikit-learn** ([`sklearn/`](sklearn/)): Build a regression model using Scikit-learn and learn the standard ML workflow.
- **Production-Oriented** ([`production/`](production/)): Understand modular project architecture, preprocessing, training, evaluation, prediction, serialization, and automated testing.

### Learning objectives

- Understand the intuition behind regression.
- Understand slope and intercept.
- Learn the mathematical derivation.
- Understand the Ordinary Least Squares (OLS) method.
- Implement Gradient Descent.
- Learn the cost function (MSE).
- Evaluate regression performance.
- Understand overfitting and underfitting.
- Learn practical, modular model development.

### Evaluation metrics

The implementations demonstrate:

- **Mean Absolute Error (MAE)**
- **Mean Squared Error (MSE)**
- **Root Mean Squared Error (RMSE)**
- **R-squared ($R^2$)**

## Module structure

| Location | What to explore |
|---|---|
| [theory/](theory/) | Mathematical and conceptual explanations |
| [from-scratch/](from-scratch/) | Manual implementation using NumPy (Gradient Descent) |
| [sklearn/](sklearn/) | Scikit-learn implementation |
| [examples/](examples/) | Simple runnable examples |
| [datasets/](datasets/) | Sample training, testing, and prediction data |
| [outputs/](outputs/) | Reference predictions, evaluation metrics, and visualizations |
| [production/](production/) | Modular ML project with tests and serialized artifacts |

## Examples and visualizations

```bash
python from-scratch/linear_regression.py
python sklearn/linear_regression.py
python examples/custom_prediction.py
python outputs/visualizations/generate_plots.py
```

Read the intercept and slope from the fitted line. Compare the [training loss](outputs/visualizations/gradient_descent_loss.png) and [residuals](outputs/visualizations/residual_plot.png).

![Best fit line](outputs/visualizations/best_fit_line.png)

### Expected output

On the provided synthetic dataset (`exam_score = 20 + 10 * study_hours`), the test set (`study_hours` = 8, 9) yields:

| Study Hours | Actual Score | Predicted Score |
| :--- | :--- | :--- |
| 8 | 100 | 100.0 |
| 9 | 110 | 110.0 |

And metrics:

```json
{
  "MAE": 0.0,
  "MSE": 0.0,
  "RMSE": 0.0,
  "R2": 1.0
}
```

> **Note**: These are reference values for a deliberately noiseless synthetic dataset, not a claim about real-world performance.

### Troubleshooting

1. **`ValueError: Expected 2D array, got 1D array instead`** (Scikit-learn):
   - **Cause**: Passing `train_data["study_hours"]` (a 1D Series) instead of `train_data[["study_hours"]]` (a 2D DataFrame).
   - **Fix**: Always pass a 2D array/DataFrame for `X` in Scikit-learn.
2. **Gradient Descent diverges (`nan` or huge coefficients)**:
   - **Cause**: Learning rate `learning_rate` is too large for the feature scale.
   - **Fix**: Lower `learning_rate` (e.g., `0.01` or `0.001`) or standardize features before fitting.
3. **Feature name mismatch during inference**:
   - **Cause**: Passing columns in a different order or with different names at prediction time.
   - **Fix**: Enforce column validation and ordering in a shared preprocessing module (as shown in `production/src/preprocessing.py`).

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

> Can two different coefficient vectors fit every training row equally well?

## References

- [Scikit-learn LinearRegression Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)
- [An Introduction to Statistical Learning (ISLR) — Chapter 3: Linear Regression](https://www.statlearning.com/)
- [Andrew Ng — Machine Learning Specialization (Gradient Descent & Linear Regression)](https://www.coursera.org/specializations/machine-learning-introduction)

### Intended audience

- Students learning Machine Learning.
- Beginners implementing ML algorithms.
- Developers learning Scikit-learn.
- Aspiring Machine Learning Engineers.
- Anyone interested in understanding how ML models work internally.

[Back to the repository](../../README.md) · [Back to quick start](#quick-start)
