# Elastic Net Regression (L1 + L2 Regularization)

Elastic Net combines **Ridge (L2)** and **Lasso (L1)** regularization into a single objective function:

$$J(\beta) = \text{MSE} + \lambda \left[ \rho \sum_{j=1}^{p} |\beta_j| + \frac{1 - \rho}{2} \sum_{j=1}^{p} \beta_j^2 \right]$$

In Scikit-learn:
- `alpha` controls total regularization strength ($\lambda$).
- `l1_ratio` controls the L1/L2 mixture ($\rho \in [0, 1]$).

---

## Why Elastic Net?

- **Ridge alone** shrinks coefficients smoothly, but generally does not eliminate irrelevant features.
- **Lasso alone** can zero out irrelevant features, but when features are strongly correlated, it may arbitrarily pick one and discard the others.
- **Elastic Net** gets the best of both worlds: it performs **automatic feature selection** (L1) while **handling correlated feature groups** smoothly (L2).

---

## What You Will Learn

This module provides three complementary implementations—plus the full **House Price Prediction Regularization Comparison** (Linear vs. Ridge vs. Lasso vs. Elastic Net):

- **From Scratch** ([`from-scratch/`](from-scratch/)): Implement Elastic Net using pure Python and NumPy via **Coordinate Descent** combining soft-thresholding (L1) and denominator shrinkage (L2).
- **Scikit-learn** ([`sklearn/`](sklearn/)): Tune both `alpha` and `l1_ratio` using `GridSearchCV` + `Pipeline` and compare Linear, Ridge, Lasso, and Elastic Net side-by-side.
- **Production-Oriented** ([`production/`](production/)): Modular `Pipeline` (`StandardScaler` -> `ElasticNet`), centralized config, input validation, `GridSearchCV` tuning, artifact serialization, and `pytest` test suite.

---

## Repository Structure

| Folder | Purpose |
| :--- | :--- |
| `theory/` | Elastic Net math, Ridge vs. Lasso vs. Elastic Net comparison, revision sheet, and quiz |
| `from-scratch/` | NumPy Coordinate Descent implementation (L1 + L2) |
| `sklearn/` | Scikit-learn Elastic Net, `l1_ratio` sweep, and `GridSearchCV` pipeline |
| `production/` | Modular ML `Pipeline` project with `pytest` tests and serialized bundle |
| `datasets/` | House Price Prediction train, test, and sample inference CSVs |
| `outputs/` | Evaluation metrics, predictions, and comparison visualizations |
| `examples/` | Minimal runnable beginner scripts & 4-model comparison |

---

## Getting Started

Navigate to this module:

```bash
cd Supervised-Learning/Elastic-Net
```

Install dependencies:

```bash
pip install numpy pandas matplotlib scikit-learn joblib pytest
```

### Run Implementations

- **From Scratch**:

  ```bash
  python from-scratch/elastic_net.py
  ```

- **Scikit-learn (GridSearchCV & Model Comparison)**:

  ```bash
  python sklearn/elastic_net.py
  ```

- **Examples**:

  ```bash
  python examples/basic_example.py
  python examples/model_comparison.py
  ```

- **Production Pipeline & Tests**: Follow [production/README.md](production/README.md).

- **Generate Visualizations**:

  ```bash
  python outputs/visualizations/generate_plots.py
  ```
