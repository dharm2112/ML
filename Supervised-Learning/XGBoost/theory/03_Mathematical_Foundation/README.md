# 3 · Derive the regularized objective

Write the current raw score as zᵢ = b + Σ fₖ(xᵢ), with shrinkage absorbed into each stored tree. For a base margin of 6 and two contributions −1 and −0.4, the result is 4.6. The objective trades prediction error against tree complexity.

$$\mathcal L=\sum_i l(y_i,z_i)+\sum_k\Omega(f_k).$$

For a new tree f, earlier trees are fixed. Expand each loss around zᵢ. Denote the first derivative by gᵢ and the second by hᵢ. Drop terms independent of the new tree.

$$Q(f)=\sum_i[g_i f(x_i)+\tfrac12 h_i f(x_i)^2]+\Omega(f).$$

The linear term estimates the direction of improvement. Curvature estimates how quickly that improvement changes. For half squared error with y=2, z=6, g=4 and h=1. A correction of −2 predicts a change of −8 + 2 = −6 before penalties. The actual loss falls from 8 to 2. A first-order estimate alone would predict −8.

For binary log loss, l = log(1+exp z)−yz. Differentiating gives g=p−y then h=p(1−p). At y=1 and z=0, p=.5, g=−.5, h=.25. A unit correction predicts a change of −.375. Actual loss falls from .693 to .313. Here the approximation is local.

**Initialization** depends on the objective. XGBoost can estimate an intercept from labels, including vector intercepts for supported tasks. Set `base_score` explicitly for reproducible hand examples. For logistic probability .2, the corresponding margin is log(.2/.8)=−1.386. Per-row `base_margin` supplies raw starting scores. See [the parameter guide](https://xgboost.readthedocs.io/en/stable/parameter.html).

## Practice

Compute full squared-error derivatives for the first example. They double to 8 and 2. Show why changing the loss scale while keeping regularization fixed can change predictions.

[Course guide](../../README.md) · [Next lesson](../04_Tree_Structure/README.md)
