# Polynomial Regression

Polynomial Regression is a supervised machine learning algorithm used to predict continuous numerical values when the relationship between input features and the target variable is **non-linear (curved)**.

It works by transforming input features into polynomial features ($x, x^2, x^3, \dots$) and fitting a linear model in that expanded feature space.

---

## Example: Employee Salary Prediction

Suppose we want to predict an employee's salary based on years of experience:

| Experience (Years) | Salary |
| :--- | :--- |
| 1 | 20,000 |
| 2 | 25,000 |
| 3 | 40,000 |
| 4 | 65,000 |
| 5 | 100,000 |

Salary does not grow at a constant linear rate—it accelerates with experience. Polynomial Regression (degree 2) captures this curve cleanly.

---

## What You Will Learn

This module provides three complementary implementations:

- **From Scratch** ([`from-scratch/`](from-scratch/)): Implement polynomial feature expansion, feature standardization, Batch Gradient Descent, and regularized Normal Equation using only Python and NumPy.
- **Scikit-learn** ([`sklearn/`](sklearn/)): Compare degrees 1, 2, 3, 4, and 10 on train/test splits, inspect underfitting vs. overfitting, and select degrees with cross-validation.
- **Production-Oriented** ([`production/`](production/)): Modular `Pipeline` (`PolynomialFeatures` -> `StandardScaler` -> `Ridge`), centralized config, input validation, artifact serialization, and `pytest` test suite.

---

## Mathematical Foundation

For a single input feature with degree $d$:

$$\hat{y} = \beta_0 + \beta_1 x + \beta_2 x^2 + \cdots + \beta_d x^d$$

Where:
- $x$: Input feature
- $\hat{y}$: Predicted value
- $\beta_0$: Intercept (bias)
- $\beta_1, \dots, \beta_d$: Learned coefficients
- $d$: Polynomial degree controlling curve complexity

See [theory/concepts.md](theory/concepts.md) for full derivations, feature scaling rationale, interaction terms, bias-variance trade-off, interview Q&A, and quiz answers.

---

## Repository Structure

| Folder | Purpose |
| :--- | :--- |
| `theory/` | Complete learning notes, math, interview Q&A, and quiz |
| `from-scratch/` | NumPy implementation (feature expansion, GD, and closed-form Ridge) |
| `sklearn/` | Scikit-learn degree comparison and cross-validation scripts |
| `production/` | Modular ML `Pipeline` project with `pytest` tests and serialized bundle |
| `datasets/` | Employee Salary training, testing, and sample inference CSVs |
| `outputs/` | Evaluation metrics, predictions, and visualization plots |
| `examples/` | Minimal runnable beginner scripts |

---

## Getting Started

Navigate to this module:

```bash
cd Supervised-Learning/Polynomial-Regression
```

Install dependencies:

```bash
pip install numpy pandas matplotlib scikit-learn joblib pytest
```

### Run Implementations

- **From Scratch**:

  ```bash
  python from-scratch/polynomial_regression.py
  ```

- **Scikit-learn (Degree Comparison & CV)**:

  ```bash
  python sklearn/polynomial_regression.py
  ```

- **Examples**:

  ```bash
  python examples/basic_example.py
  python examples/degree_comparison.py
  ```

- **Production Pipeline & Tests**: Follow [production/README.md](production/README.md).

- **Generate Visualizations**:

  ```bash
  python outputs/visualizations/generate_plots.py
  ```

---

## Common Pitfalls and Solutions

1. **Exploding gradients or `nan` weights in high degrees**:
   - **Cause**: Unscaled powers ($x^4, x^5$) span vastly different magnitudes.
   - **Fix**: Standardize polynomial features (`StandardScaler`) before fitting.
2. **Fitting `PolynomialFeatures` on test data**:
   - **Cause**: Calling `fit_transform()` on `X_test` instead of `transform()`.
   - **Fix**: Wrap preprocessing and modeling in a Scikit-learn `Pipeline`.
3. **Overfitting with high polynomial degrees**:
   - **Cause**: High degree ($d \ge 8$) fits noise on small datasets and fails on unseen points.
   - **Fix**: Select $d$ using cross-validation and apply `Ridge` regularization.

---

## Further Learning Resources

- [Scikit-learn PolynomialFeatures Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html)
- [Scikit-learn Underfitting vs. Overfitting Example](https://scikit-learn.org/stable/auto_examples/model_selection/plot_underfitting_overfitting.html)
- [An Introduction to Statistical Learning (ISLR) — Chapter 7: Moving Beyond Linearity](https://www.statlearning.com/)
