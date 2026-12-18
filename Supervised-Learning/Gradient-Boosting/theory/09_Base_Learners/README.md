# 9 · CART as the weak learner

A regression tree partitions rows with binary questions and returns one continuous value per terminal region. Even classification boosting trains regression trees because the target is a real-valued direction. A classification tree would optimize label purity and discard the magnitude of that direction.

## Score a split

CART tries thresholds between distinct sorted values. For squared fitting error, the parent sum of squares minus the two child sums simplifies to

$$\Delta=\frac{n_L n_R}{n_L+n_R}(\bar r_L-\bar r_R)^2.$$

Expand each child’s deviations around the common parent mean to obtain this between-group term. For [−4,−2,2,4] the middle split gains 36, reducing SSE from 40 to 4. Splitting after the first row gains only 21.33. Friedman’s improvement score gives the same ranking for these candidates.

A depth-d binary tree has at most 2ᵈ leaves. Stumps capture main effects. Deeper paths express interactions but may isolate noise. Limit leaf count or require minimum child support. Cost-complexity pruning trades fit against a penalty per leaf. After the structure is chosen, replace region outputs with loss-specific steps.

![Residual depth and stage comparisons](../../outputs/visualizations/regularization.png)

## Practice

Use the upper-right panel from [classic.py](../../sklearn/classic.py). Which depth minimizes first-stage validation MSE? Explain why it may differ from the best depth across many stages.

[Module guide](../../README.md) · [Next lesson](../10_Learning_Rate_and_Estimators/README.md)
