# 10 Data Preprocessing

**Goal** — Prepare meaningful features without leakage.

## Build a feature table you can reproduce

1. Choose the observation unit. For segmentation one row represents a customer as of a fixed date. Drop IDs from the fitting columns.
2. Split before estimating medians, scaling factors or PCA directions. Fit on training rows and transform later batches with those fitted objects.
3. Inspect missingness and extreme values. Median imputation can produce repeated values. Check whether unusual observations are recording errors or precisely the behavior under study.
4. Inspect correlated features. Order count and total spend may encode similar information. Exact linear dependence makes a full covariance singular.
5. Pick dimensions with enough observations to estimate their spread. For images compare raw features against a lower-dimensional representation.

| Transformation | Effect |
|---|---|
| StandardScaler | Center on the mean and scale by standard deviation. Useful for mixed units. |
| MinMaxScaler | Map training extrema to 0 and 1. An extreme can compress the middle. |
| RobustScaler | Center on median and divide by interquartile range. Large values remain visible. |

An invertible rescaling can be absorbed by an unrestricted Gaussian with transformed parameters. In practice initialization, covariance constraints and a fixed diagonal regularizer can change the solution. Absolute densities also change with units. Compare likelihoods on the same representation.

The [customer experiment](../../examples/projects.py) compares hard assignments under all three transforms using ARI. The [service pipeline](../../production/segments.py) stores imputation and scaling alongside the model.

**Exercise.** Compare [the three ARIs](../../outputs/projects.json). Explain why two similar ARIs do not establish identical posterior vectors.

[Previous lesson](../09_Advanced_Concepts/README.md) · [Module guide](../../README.md) · [Next lesson](../11_Real_World_Projects/README.md)
