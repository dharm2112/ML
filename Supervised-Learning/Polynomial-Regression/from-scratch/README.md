# From-Scratch Polynomial Regression

This folder implements Polynomial Regression using only **Python** and **NumPy**.

## Key Concepts Demonstrated

1. **Polynomial Feature Expansion**: Builds $[x, x^2, \dots, x^d]$ without Scikit-learn's `PolynomialFeatures`.
2. **Feature Standardization**: Scales each polynomial column to zero mean and unit variance using training statistics only, preventing exploding gradients and ill-conditioned matrices.
3. **Two Solvers**:
   - `method="closed_form"`: Ridge-stabilized Normal Equation $(Z^T Z + \alpha I)\theta = Z^T y$ (with unpenalized intercept).
   - `method="gradient_descent"`: Batch Gradient Descent with MSE `loss_history_` tracking.

## Run

From `Supervised-Learning/Polynomial-Regression/`:

```bash
python from-scratch/polynomial_regression.py
```
