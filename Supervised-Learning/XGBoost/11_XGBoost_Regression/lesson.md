# 11 · Regression objectives

The [four-row model](../20_From_Scratch/newton.py) starts at 6. Its first split gives unshrunk weights −2 and 2. At rate .5, the predictions [5,5,7,7] have MSE (9+1+1+9)/4 = 5. Each subsequent tree recomputes gradients and curvature from the running prediction.

| Objective | What it estimates | Worked row with truth 5 and prediction 3 |
|---|---|---|
| reg:squarederror | Conditional mean | Half squared loss 2, gradient −2, curvature 1 |
| reg:absoluteerror | Conditional median | Absolute error 2, direction +1 |
| reg:pseudohubererror | Smooth robust center | At unit scale, √(1+4)−1 ≈ 1.236 |
| reg:squaredlogerror | Error on log(1+y) scale | Half of (log 4−log 6)² ≈ .082 |
| reg:quantileerror | Conditional quantile | q=.9 penalizes this underestimate by 1.8 |

For unit pseudo-Huber with e=z−y, the gradient is e/√(1+e²) and curvature (1+e²)⁻³ᐟ². At e=−2 they are −.894 and .0894. Tiny curvature far from the target can cause a large step. The [API demo](../22_Native_API/apis.py) starts at the training median and caps steps. Log objectives require labels greater than −1. Nonsmooth objectives can use special leaf updates, so the ordinary smooth Hessian derivation has limits.

[Housing](../23_Projects/projects.py) compares classic boosting and two XGBoost fits under the same metric. Read RMSE in price units, inspect the largest residual and judge quantile predictions with pinball loss and coverage.

## Practice

For y=3 and prediction 5 calculate the .9 quantile loss. Compare the 0.2 penalty against 1.8 above. Train lower and upper quantiles and count interval crossings.

[Course guide](../README.md) · [Next lesson](../12_XGBoost_Classification/lesson.md)
