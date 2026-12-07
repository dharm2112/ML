# Scikit-learn Polynomial Regression

This folder demonstrates Polynomial Regression using `scikit-learn`:

- Comparing degrees `1, 2, 3, 4, 10` on `train.csv` and `test.csv` to observe **underfitting** (degree 1), **good generalization** (degree 2), and **overfitting** (degree 10).
- Selecting the best degree via **5-fold cross-validation** using a `Pipeline` (`PolynomialFeatures` -> `StandardScaler` -> `Ridge`).
- Running inference on `datasets/sample_input.csv` without data leakage.

## Run

From `Supervised-Learning/Polynomial-Regression/`:

```bash
python sklearn/polynomial_regression.py
```
