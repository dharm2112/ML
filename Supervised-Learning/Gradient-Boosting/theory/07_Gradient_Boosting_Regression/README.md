# 7 · Regression from two stumps

Order the rows by area and use [2,4,8,10] as prices. Minimizing Σ(yᵢ−c)² gives 2Σ(c−yᵢ)=0, hence c=6. With depth one and learning rate 0.5, the best first split lies between the second and third rows.

| Stage | Raw predictions | Next residuals | MSE |
|---|---|---|---:|
| Constant | 6, 6, 6, 6 | −4, −2, 2, 4 | 10 |
| Tree 1 | 4.5, 4.5, 7.5, 7.5 | −2.5, −0.5, 0.5, 2.5 | 3.25 |
| Tree 2 | 3.75, 3.75, 8.25, 8.25 | −1.75, 0.25, −0.25, 1.75 | 1.5625 |

The first leaves output −3 and 3. The second leaves output −1.5 and 1.5. For a new row routed right twice, the prediction is 6 + 0.5(3 + 1.5) = 8.25. The [scratch demo](../../from-scratch/boost.py) reproduces the table.

## Let the loss choose the leaf

- **Squared error** — Set the sum of updated residuals to zero to obtain their old mean.
- **Absolute error** — Move until at least half the observations lie on either side. This gives a median residual.
- **Quantile** — Set the fraction of residuals below the correction to q, allowing ties. Use the empirical q-quantile.
- **Huber** — Seek a zero of the summed clipped residuals after the correction. A robust implementation can approximate this with a median plus an adjustment based on clipped deviations. In classic scikit-learn boosting, alpha controls the residual percentile for Huber or the target quantile for quantile loss.

For residuals [1,2,30] the mean is 11 and median is 2. With δ = 2, the Huber equation is (1−γ)+(2−γ)+2=0 near the optimum, giving 2.5. Compare [all four sklearn losses](../../examples/projects.py) using task-appropriate metrics.

## Practice

Change the rate to one and recompute the first row of predictions. Explain why nonzero error remains even with a full step.

[Module guide](../../README.md) · [Next lesson](../08_Gradient_Boosting_Classification/README.md)
