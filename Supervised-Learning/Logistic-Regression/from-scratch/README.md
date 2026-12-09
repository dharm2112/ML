# From-Scratch Logistic Regression (NumPy)

Pure NumPy implementation of binary Logistic Regression without Scikit-learn.

## What Is Implemented

- `sigmoid(z)`: Numerically stable $\frac{1}{1 + e^{-z}}$.
- `compute_odds(p)` and `compute_log_odds(p)`: Probability $\leftrightarrow$ Odds $\leftrightarrow$ Logit conversions.
- `binary_cross_entropy(y_true, y_prob)`: Binary Cross-Entropy (Log Loss).
- `LogisticRegressionScratch`: Batch Gradient Descent optimizer with optional L2 regularization, `fit()`, `predict_proba()`, `predict(threshold=...)`, and `score()`.

## Run

```bash
python from-scratch/logistic_regression.py
```
