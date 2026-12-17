# 2 · The gradient boosting ideas we need

For four prices [2,4,8,10] the best constant under squared loss is 6. The residuals y−F are [−4,−2,2,4]. A stump separating the first two rows from the others predicts mean corrections [−3,−3,3,3]. With rate 0.5, predictions become [4.5,4.5,7.5,7.5].

An additive model updates Fₘ = Fₘ₋₁ + ηfₘ. After the first update the old trees stay fixed. The next targets become [−2.5,−0.5,0.5,2.5]. This is descent in function space because the algorithm adjusts fitted values through a new function of x.

For half squared error the pseudo-residual equals the ordinary residual. For log loss it is y−p. With label 1 and probability 0.8, the next direction is 0.2. A regression tree can fit those real numbers even when the final action is binary.

Classic boosting already supports shrinkage, depth limits, sampling and some Newton leaf updates. XGBoost also incorporates curvature and explicit leaf penalties into split scoring. Histogram learning and missing-value support depend on implementation. Compare [the earlier module](../../../Gradient-Boosting/README.md) and the [shared experiment](../../examples/compare.py).

## Practice

Calculate MSE before and after the first stump. Check 10 and 3.25. Repeat with corrections of magnitude 2 and explain which step shrinks more.

[Course guide](../../README.md) · [Next lesson](../03_Mathematical_Foundation/README.md)
