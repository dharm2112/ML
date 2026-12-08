# Lasso Regression — Scikit-learn

Demonstrates:

1. Baseline `LinearRegression` inside a `StandardScaler` `Pipeline`.
2. Comparing `Lasso(alpha=...)` across `[0.01, 0.1, 1.0, 5.0, 10.0]` and observing zeroed coefficients.
3. Tuning `regressor__alpha` with 5-fold `GridSearchCV`.

## Run

```bash
python sklearn/lasso_regression.py
```
