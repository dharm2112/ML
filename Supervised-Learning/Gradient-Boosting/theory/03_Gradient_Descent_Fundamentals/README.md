# 3 · Gradient descent in numbers

An objective assigns a cost to candidate parameters. The derivative measures cost change per unit movement. In several dimensions, hold the other coordinates fixed to compute each partial derivative. Collect these slopes into the gradient.

For a small vector step d, the first-order change is ∇J(w)·d. Choosing d = −η∇J(w) gives −η‖∇J(w)‖². This is a local approximation. A large step can still overshoot.

## Fit a constant

For targets [2,4,8,10] minimize J(w) = Σ(w−yᵢ)²/(2n). Differentiating term by term gives w−6. From w = 0 at rate 0.25, the next estimates are 1.5, 2.625 and 3.46875. The convex quadratic has one global minimum at 6, with loss 5. A nonconvex objective can have local minima that beat only nearby alternatives.

![Comparison of update noise](../../outputs/visualizations/descent.png)

[descent.py](../../examples/descent.py) uses all four rows for batch descent, one for stochastic descent and two for mini-batches. Sampling adds noise but lowers the work per update. At the optimum individual gradients can remain nonzero.

Ordinary descent updates parameters of a fixed model. Gradient boosting keeps the existing predictors and approximates the desired change in their output with a new function.

## Practice

Derive w_next − 6 = (1−η)(w−6). Predict behavior at rates 1, 1.5, 2 and 2.1, then call descend with each rate.

[Module guide](../../README.md) · [Next lesson](../04_Loss_Functions/README.md)
