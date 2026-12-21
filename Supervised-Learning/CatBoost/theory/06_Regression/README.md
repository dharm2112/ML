# 6 · Regression

**Goal** — Engineer features and measure housing errors.

Run `python sklearn/projects.py`. The housing example reads 80 training and 20 test rows. It computes space per bedroom, guarding the denominator at one. Fixed age boundaries at 10 and 25 create three categorical bands. The model also retains numeric age, allowing splits within each band.

CatBoostRegressor minimizes RMSE with a 100-tree budget. For error e=prediction−truth, MAE averages |e|, MSE averages e² and RMSE is its square root. R² is one minus the residual sum of squares divided by the total squared deviation from the test mean. A negative R² is possible.

The saved MAE was 4.63 lakhs, MSE 37.26 squared lakhs, RMSE 6.10 lakhs and R² 0.955. The largest absolute error occurred at zero-based test row 6. Inspect its neighborhood in the training set before drawing a conclusion from 20 observations.

## Check the calculation

```python
from math import sqrt
errors = [-2, 2, 8]
print(sum(map(abs, errors))/3, sqrt(sum(e*e for e in errors)/3))
```

MAE is 4 while RMSE is about 4.90. Squaring gives the eight-unit error more influence.

[Explore the implementation](../../sklearn/projects.py)

## Practice

How would you test whether the categorical age band helps when raw age is already available?

[Module guide](../../README.md) · [Previous lesson](../05_Classification/README.md) · [Next lesson](../07_Hyperparameter_Tuning/README.md)
