# Lasso Regression (L1 Regularization)

Lasso (**Least Absolute Shrinkage and Selection Operator**) Regression is a regularized version of Linear Regression that adds an **L1 penalty** (the sum of absolute feature coefficients) to the loss function.

$$J(\beta) = \text{MSE} + \lambda \sum_{j=1}^{p} |\beta_j|$$

Its defining property: **Lasso can shrink irrelevant feature coefficients to exactly zero**, performing automatic feature selection.

---

## Why Lasso Regression?

When a dataset contains many features—some meaningful and some noisy or irrelevant (e.g., `decorative_index`, `wall_color`, `random_id`)—Lasso:

- Shrinks coefficients toward zero.
- Sets weak or irrelevant coefficients to **exact `0.0`**, producing simpler, sparse models.
- Helps identify which features actually drive predictions.

---

## What You Will Learn

This module provides three complementary implementations:

- **From Scratch** ([`from-scratch/`](from-scratch/)): Implement Lasso Regression using pure Python and NumPy via **Coordinate Descent with Soft-Thresholding** and feature standardization.
- **Scikit-learn** ([`sklearn/`](sklearn/)): Compare OLS (`LinearRegression`) vs. `Lasso` across multiple `alpha` values, inspect zeroed-out coefficients, and tune `alpha` with `GridSearchCV` + `Pipeline`.
- **Production-Oriented** ([`production/`](production/)): Modular `Pipeline` (`StandardScaler` -> `Lasso`), centralized config, input validation, `GridSearchCV` tuning, artifact serialization, and `pytest` test suite.

---

## Repository Structure

| Folder | Purpose |
| :--- | :--- |
| `theory/` | Complete notes on L1 math, sparsity geometry, feature selection, and interview Q&A |
| `from-scratch/` | NumPy Coordinate Descent implementation with soft-thresholding |
| `sklearn/` | Scikit-learn Lasso, alpha sweep, and `GridSearchCV` pipeline |
| `production/` | Modular ML `Pipeline` project with `pytest` tests and serialized bundle |
| `datasets/` | House Price Prediction train, test, and sample inference CSVs |
| `outputs/` | Evaluation metrics, predictions, and visualization plots |
| `examples/` | Minimal runnable beginner scripts |

---

## Getting Started

Navigate to this module:

```bash
cd Supervised-Learning/Lasso-Regression
```

Install dependencies:

```bash
pip install numpy pandas matplotlib scikit-learn joblib pytest
```

### Run Implementations

- **From Scratch**:

  ```bash
  python from-scratch/lasso_regression.py
  ```

- **Scikit-learn (Alpha Comparison & GridSearchCV)**:

  ```bash
  python sklearn/lasso_regression.py
  ```

- **Examples**:

  ```bash
  python examples/basic_example.py
  python examples/feature_selection.py
  ```

- **Production Pipeline & Tests**: Follow [production/README.md](production/README.md).

- **Generate Visualizations**:

  ```bash
  python outputs/visualizations/generate_plots.py
  ```
