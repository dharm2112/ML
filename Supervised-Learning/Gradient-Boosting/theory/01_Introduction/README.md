# 1 · Watch the next tree learn

Suppose four homes ordered by size sell for 2, 4, 8 and 10 units. Predicting 6 for everyone leaves errors −4, −2, 2 and 4. A single split between the middle homes separates the low estimates from the high ones. One small tree can describe the **correction** even when it cannot predict every price perfectly.

## The training loop

1. Start with the best constant prediction for the loss.
2. Evaluate the direction in which each training prediction should move.
3. Fit a small regression tree to those directions. Compute a useful step inside each leaf.
4. Add a fraction of the step to the running score. Recalculate the next targets.

At inference, route a new row through all retained trees and sum their contributions. No true label is needed. For classification transform the final raw scores into probabilities.

![Separate bootstrap fits and successive residual fits](../../outputs/visualizations/stages.png)

Read [the experiment](../../examples/stages.py) by column. The top row averages trees that each see the original response on a bootstrap sample. The middle row shows the changing residual target. The bottom row adds half of each correction. Training MSE falls from 0.170 to 0.070 to 0.035. Only validation can tell whether this helps unseen rows.

## Why boosting?

Early adaptive boosting work focused on combining weak classifiers. [Friedman’s 2001 formulation](https://doi.org/10.1214/aos/1013203451) connects sequential fitting to optimization over functions. Changing the loss lets the same strategy handle prices, churn probabilities or upper demand quantiles.

Trees split nonlinear relationships and can represent feature interactions with little scaling. Sequential fitting limits training parallelism and repeated corrections can chase noisy labels. Start with a simpler baseline when data are scarce, extrapolation is essential or inference has a tight time budget. Compare a random forest when averaging high-variance trees is the main goal.

## Practice

Run `python examples/stages.py`. Before changing 0.5 to 1, predict how the second row of the figure will change. Check whether the third tree still improves validation on a new sample.

[Module guide](../../README.md) · [Next lesson](../02_Ensemble_Learning/README.md)
