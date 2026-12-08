# Ridge Regression (L2 Regularization)

Ridge Regression is a regularized version of Linear Regression that adds an **L2 penalty** (the sum of squared feature coefficients) to the loss function to prevent overfitting and handle multicollinearity.

$$J(\beta) = \text{MSE} + \lambda \sum_{j=1}^{p} \beta_j^2$$

In Scikit-learn, $\lambda$ is controlled by the `alpha` parameter.

---

## Why Ridge Regression?

When a linear model has many features—or features that are strongly correlated (e.g., `area`, `bedrooms`, `bathrooms`)—ordinary least squares (OLS) can assign overly large, unstable weights. Ridge Regression:

- Shrinks all feature coefficients smoothly toward zero (without generally setting them to exactly zero).
- Reduces model variance and improves generalization on unseen data.
- Distributes weights across correlated features instead of arbitrarily dropping one.

---

## What You Will Learn

This module provides three complementary implementations:

- **From Scratch** ([`from-scratch/`](from-scratch/)): Implement Ridge Regression using pure Python and NumPy via both **Closed-Form Normal Equation** ($(X^TX + \lambda I)^{-1}X^Ty$) and **Batch Gradient Descent** with feature standardization and unpenalized intercept.
- **Scikit-learn** ([`sklearn/`](sklearn/)): Compare OLS (`LinearRegression`) vs. `Ridge` across multiple `alpha` values, inspect coefficient shrinkage, and tune `alpha` with `GridSearchCV` + `Pipeline`.
- **Production-Oriented** ([`production/`](production/)): Modular `Pipeline` (`StandardScaler` -> `Ridge`), centralized config, input validation, `GridSearchCV` tuning, artifact serialization, and `pytest` test suite.

---

## Repository Structure

| Folder | Purpose |
| :--- | :--- |
| `theory/` | Complete notes on overfitting, L2 math, scaling, CV, and interview Q&A |
| `from-scratch/` | NumPy implementation (Closed-form Ridge & Gradient Descent) |
| `sklearn/` | Scikit-learn Ridge, alpha sweep, and `GridSearchCV` pipeline |
| `production/` | Modular ML `Pipeline` project with `pytest` tests and serialized bundle |
| `datasets/` | House Price Prediction train, test, and sample inference CSVs |
| `outputs/` | Evaluation metrics, predictions, and visualization plots |
| `examples/` | Minimal runnable beginner scripts |

---

## Getting Started

Navigate to this module:

```bash
cd Supervised-Learning/Ridge-Regression
```

Install dependencies:

```bash
pip install numpy pandas matplotlib scikit-learn joblib pytest
```

### Run Implementations

- **From Scratch**:

  ```bash
  python from-scratch/ridge_regression.py
  ```

- **Scikit-learn (Alpha Comparison & GridSearchCV)**:

  ```bash
  python sklearn/ridge_regression.py
  ```

- **Examples**:

  ```bash
  python examples/basic_example.py
  python examples/alpha_comparison.py
  ```

- **Production Pipeline & Tests**: Follow [production/README.md](production/README.md).

- **Generate Visualizations**:

  ```bash
  python outputs/visualizations/generate_plots.py
  ```

---

## Common Pitfalls

1. **Forgetting to scale features**: Because Ridge penalizes $\sum \beta_j^2$, unscaled features with different units (e.g., `area` in thousands vs. `bedrooms` in single digits) receive uneven penalties. Always standardize with `StandardScaler` inside a `Pipeline`.
2. **Data leakage during scaling**: Never fit `StandardScaler` on the full dataset before splitting. Fit only on training data (`Pipeline` handles this automatically).
3. **Penalizing the intercept**: The bias term $\beta_0$ should not be penalized; only feature weights $\beta_1, \dots, \beta_p$ are regularized.
4. **Setting `alpha` too high**: Excessive regularization causes underfitting (high training and test error). Use `GridSearchCV` to select `alpha`.
