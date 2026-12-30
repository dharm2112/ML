# 02 Internal Working

**Goal** — Follow one observation through EM.

## What the model stores

Each of K components has a mean vector μ, a covariance matrix Σ and a mixing weight π. The mean sets the center. Covariance sets the shape. Nonnegative weights sum to one. The **latent variable** z records which component generated a row. We observe only x.

For fixed parameters the probability density function (PDF) describes the distribution over x. Once x is fixed, view the same expression as a function of the parameters to obtain a likelihood. Independent rows multiply their densities. Taking logs turns the product into a sum.

## Follow one row

Suppose A and B have weights 0.6 and 0.4. At x their densities are 0.1 and 0.3. The weighted contributions are 0.06 and 0.12. They sum to a mixture density of 0.18.

1. Initialize means, covariances and weights.
2. **Expectation.** Divide each contribution by 0.18. The row contributes 1/3 to A and 2/3 to B. These posterior shares are responsibilities.
3. **Maximization.** Pool responsibilities over all rows. Recalculate each component's share, weighted average and weighted scatter. For B this row adds 2/3 to its effective count and 2x/3 to its weighted sum.
4. Recompute the objective. Stop on sufficiently small improvement or the iteration limit. Check which condition occurred.
5. Recalculate responsibilities using the final parameters. For a hard label choose the largest entry.

EM alternates because we need the component memberships to estimate each population, yet computing memberships requires parameters. Under exact EM updates the observed log-likelihood cannot decrease. Convergence can still lead to a local solution.

**Check.** Multiply both densities by 0.01. The shares stay fixed but the mixture density drops by a factor of 100.

[Open the notebook](responsibilities.ipynb)

[Previous lesson](../01_Introduction/README.md) · [Module guide](../../README.md) · [Next lesson](../03_Mathematics/README.md)
