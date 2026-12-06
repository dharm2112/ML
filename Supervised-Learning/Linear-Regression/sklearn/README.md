# Scikit-learn Implementation

This directory demonstrates how to solve the same problem using `scikit-learn`'s `LinearRegression` estimator.

## What It Demonstrates

- Loading `datasets/train.csv`, `datasets/test.csv`, and `datasets/sample_input.csv` with `pathlib` and `pandas`.
- Keeping `X` as a 2D DataFrame (`[["study_hours"]]`) and `y` as a 1D Series (`"exam_score"`).
- Fitting `sklearn.linear_model.LinearRegression`.
- Evaluating with `MAE`, `MSE`, `RMSE`, and `R2`.
- Generating predictions on unseen sample inputs.

## How to Run

From the `Linear-Regression/` directory:

```bash
python sklearn/linear_regression.py
```

## Dependencies

- `numpy`
- `pandas`
- `scikit-learn`
