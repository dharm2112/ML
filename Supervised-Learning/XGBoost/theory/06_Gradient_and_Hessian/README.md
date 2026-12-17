# 6 · What curvature changes

A first-order update moves by −ηg. Newton’s method uses −g/h before shrinkage. With g=−.5, h=.25 and η=.1, the first step is +.05 and the damped Newton step is +.2. A tree shares its correction among rows, so sum gradients and Hessians before division.

| Loss | Gradient | Hessian | Example |
|---|---|---|---|
| Half squared | z−y | 1 | z=6, y=4 gives 2 and 1 |
| Binary log | p−y | p(1−p) | p=.8, y=1 gives −.2 and .16 |
| Multiclass log | pₖ−indicatorₖ | diag(p)−ppᵀ | Three equal classes give diagonal 2/9 and off-diagonal −1/9 |

For softmax the log normalizer couples class outputs. At equal scores and class index 1 the gradient is [1/3,−2/3,1/3]. Full Hessian rows sum to zero. Tree implementations can use a diagonal bound for efficient separate updates. See [custom objectives](https://xgboost.readthedocs.io/en/stable/tutorials/custom_metric_obj.html).

At p=.999, curvature is only .000999. A confidently wrong example could produce an extreme step. Use regularization, minimum child weight, bounded steps or a numerical floor in a custom objective. Stable sigmoid and centered softmax avoid overflow.

[The derivative tests](../../production/tests/test_newton.py) estimate slope from the difference of losses at z±ε divided by 2ε and curvature from their sum minus twice the center divided by ε². For z² at z=2 and ε=.1, the three losses are 3.61, 4 and 4.41, giving 4 and 2.

## Practice

Run [newton.py](../../from-scratch/newton.py) and check all nine entries of the three-class Hessian. Explain why four binary examples at p=.5 provide the same curvature mass as one squared-error example.

[Course guide](../../README.md) · [Next lesson](../07_Leaf_Weights_and_Split_Gain/README.md)
