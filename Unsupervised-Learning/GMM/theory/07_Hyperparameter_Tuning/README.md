# 07 Hyperparameter Tuning

**Goal** — Compare initialization, restarts and regularization.

## Start with one variable at a time

| Parameter | Decision |
|---|---|
| n_components | Compare plausible counts including one population. |
| covariance_type | Start with diag when data are sparse relative to dimension. |
| init_params | Compare kmeans and random responsibilities. |
| n_init | Keep the best training objective across independent starts. |
| max_iter | Raise the iteration budget if progress continues. |
| tol | Smaller values demand smaller changes before stopping. |
| reg_covar | Add a nonnegative floor to covariance diagonals. |
| weights_init | Supply K positive fractions summing to one. |
| means_init | Supply K centers in the fitted feature coordinates. |
| random_state | Fix the seed for replay, then vary it to probe sensitivity. |

Inspect [12 initialization runs](../../outputs/initialization.csv). The first three differ only by seed. Compare their iterations, validation scores and ARI. Multiple starts target the training objective. The winner may have a weaker validation score.

## A failure worth reproducing

If one component centers on a single row and its variance approaches zero, its peak can grow without bound. Duplicate features can also make a covariance singular. Inspect effective counts, drop redundant columns and try a simpler covariance or larger regularizer. Adding more iterations alone cannot repair a singular matrix.

**Try it.** Initialize both centers identically with equal weights and variances on the hand example. Symmetry keeps responsibilities equal and prevents a split. Break the symmetry with distinct means.

[Open the notebook](restarts.ipynb)

[Previous lesson](../06_Covariance_Types/README.md) · [Module guide](../../README.md) · [Next lesson](../08_Model_Selection/README.md)
