# Linear Regression

Linear Regression is a supervised machine learning algorithm used to predict a continuous numerical value by identifying the relationship between input features and a target variable.

It models the relationship between independent variables and a dependent variable using a linear equation.

---

## Example

Suppose we want to predict a student's exam score based on the number of hours they study.

| Study Hours | Exam Score |
| :--- | :--- |
| 1 | 35 |
| 2 | 40 |
| 3 | 50 |
| 4 | 55 |
| 5 | 65 |

Linear Regression learns the relationship between study hours and exam scores and uses it to predict scores for new students.

---

## What You Will Learn

This module provides three different implementations:

- **From Scratch** ([`from-scratch/`](from-scratch/)): Understand and implement Linear Regression using Python and NumPy without using a ready-made regression estimator.
- **Scikit-learn** ([`sklearn/`](sklearn/)): Build a regression model using Scikit-learn and learn the standard ML workflow.
- **Production-Oriented** ([`production/`](production/)): Understand modular project architecture, preprocessing, training, evaluation, prediction, serialization, and automated testing.

---

## Mathematical Foundation

For a single input feature:

$$\hat{y} = b_0 + b_1 x$$

Where:

- $x$: Input feature
- $\hat{y}$: Predicted value
- $b_0$: Intercept
- $b_1$: Slope or coefficient

For multiple input features:

$$\hat{y} = b_0 + b_1 x_1 + b_2 x_2 + \cdots + b_n x_n$$

The model learns coefficients that minimize the prediction error. See [theory/concepts.md](theory/concepts.md) for the full derivation, Gradient Descent equations, closed-form OLS solution, assumptions, and trade-offs.

---

## Learning Objectives

- Understand the intuition behind regression.
- Understand slope and intercept.
- Learn the mathematical derivation.
- Understand the Ordinary Least Squares (OLS) method.
- Implement Gradient Descent.
- Learn the cost function (MSE).
- Evaluate regression performance.
- Understand overfitting and underfitting.
- Learn practical, modular model development.

---

## Evaluation Metrics

The implementations demonstrate:

- **Mean Absolute Error (MAE)**
- **Mean Squared Error (MSE)**
- **Root Mean Squared Error (RMSE)**
- **R-squared ($R^2$)**

---

## Repository Structure

| Folder | Purpose |
| :--- | :--- |
| `theory/` | Mathematical and conceptual explanations |
| `from-scratch/` | Manual implementation using NumPy (Gradient Descent) |
| `sklearn/` | Scikit-learn implementation |
| `production/` | Modular ML project with tests and serialized artifacts |
| `datasets/` | Sample training, testing, and prediction data |
| `outputs/` | Reference predictions, evaluation metrics, and visualizations |
| `examples/` | Simple runnable examples |

---

## Getting Started

Clone the repository and navigate to this module:

```bash
git clone <YOUR_REPOSITORY_URL>
cd ML/Supervised-Learning/Linear-Regression
```

Install the required dependencies:

```bash
pip install numpy pandas matplotlib scikit-learn joblib pytest
```

### Run Implementations

- **From Scratch**:

  ```bash
  python from-scratch/linear_regression.py
  ```

- **Scikit-learn**:

  ```bash
  python sklearn/linear_regression.py
  ```

- **Production-Oriented**: Follow the instructions in [production/README.md](production/README.md).
- **Examples**:

  ```bash
  python examples/basic_example.py
  python examples/custom_prediction.py
  ```

- **Generate Visualizations**:

  ```bash
  python outputs/visualizations/generate_plots.py
  ```

---

## Expected Output (Reference)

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

---

## Common Errors and Solutions

1. **`ValueError: Expected 2D array, got 1D array instead`** (Scikit-learn):
   - **Cause**: Passing `train_data["study_hours"]` (a 1D Series) instead of `train_data[["study_hours"]]` (a 2D DataFrame).
   - **Fix**: Always pass a 2D array/DataFrame for `X` in Scikit-learn.
2. **Gradient Descent diverges (`nan` or huge coefficients)**:
   - **Cause**: Learning rate `learning_rate` is too large for the feature scale.
   - **Fix**: Lower `learning_rate` (e.g., `0.01` or `0.001`) or standardize features before fitting.
3. **Feature name mismatch during inference**:
   - **Cause**: Passing columns in a different order or with different names at prediction time.
   - **Fix**: Enforce column validation and ordering in a shared preprocessing module (as shown in `production/src/preprocessing.py`).

---

## Who Should Use This?

- Students learning Machine Learning.
- Beginners implementing ML algorithms.
- Developers learning Scikit-learn.
- Aspiring Machine Learning Engineers.
- Anyone interested in understanding how ML models work internally.

---

## Further Learning Resources

- [Scikit-learn LinearRegression Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)
- [An Introduction to Statistical Learning (ISLR) — Chapter 3: Linear Regression](https://www.statlearning.com/)
- [Andrew Ng — Machine Learning Specialization (Gradient Descent & Linear Regression)](https://www.coursera.org/specializations/machine-learning-introduction)
