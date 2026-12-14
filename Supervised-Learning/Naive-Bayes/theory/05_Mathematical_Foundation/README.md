# 5 · From likelihood to a decision

For N training rows and N_c rows of class c, the empirical prior is N_c/N. Estimate each likelihood using only the rows in its class. Under equal misclassification costs choose the maximum a posteriori **class**. This differs from using a prior to estimate a model **parameter** in lesson 2.

$$s_c=\log P(c)+\sum_j\log P(x_j\mid c),\qquad \hat c=\arg\max_c s_c.$$

The evidence cancels in the ranking. Log is increasing, so it preserves the winner. The spam scores log(0.12) ≈ −2.120 and log(0.04) ≈ −3.219 select spam. For a normalized log posterior, subtract the log of the sum of exponentiated scores.

## Stable normalization

Multiplying 500 factors of 0.01 gives 10⁻¹⁰⁰⁰, which rounds to zero in double precision. Summing logs gives about −2302.59. Set m = max(s) and compute

$$\log P(c\mid x)=(s_c-m)-\log\sum_j\exp(s_j-m).$$

The largest exponential is now one. A true zero likelihood still has log value −∞. If every class assigns zero mass, normalization is undefined. Use an appropriate smoothing model.

## Try it yourself

Normalize [−1001, −1000, −1002] after shifting. Compare with direct exponentiation and check the winning index.

[Module guide](../../README.md) · [Next lesson](../06_Smoothing_Techniques/README.md)
