# 5 · Residuals and pseudo-residuals

A residual is the observed response minus its fitted value. In linear regression the fitted value comes from a line or hyperplane. In a tree it comes from the row’s leaf. A positive residual means the fitted value is low.

A pseudo-residual is the negative derivative of the chosen loss with respect to the current raw output. It tells the next learner which way to move. Holding the old model fixed is essential when building all targets for one stage.

| Truth | Current | Residual and half-squared direction | Absolute direction | Huber direction at δ=2 |
|---:|---:|---:|---:|---:|
| 2 | 6 | −4 | −1 | −2 |
| 4 | 6 | −2 | −1 | −2 |
| 8 | 6 | 2 | 1 | 2 |
| 10 | 6 | 4 | 1 | 2 |

For full MSE the directions double. For binary log loss a true positive with probability 0.8 needs a direction of 0.2. Its raw logit is 1.386. Subtracting that raw logit from the label would point the wrong way.

![Residuals change at each stage](../../outputs/visualizations/stages.png)

Read the middle row. After a correction, residuals can flip sign even when the average loss declines. Large corrections on individual rows may hurt neighbors in the same leaf.

## Practice

Use [the loss functions](../../examples/losses.py) on residuals [−4,−2,2,40]. Explain why the squared-loss split may be dominated by one row.

[Module guide](../../README.md) · [Next lesson](../06_Mathematical_Foundation/README.md)
