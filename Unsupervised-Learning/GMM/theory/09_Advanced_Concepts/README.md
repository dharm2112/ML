# 09 Advanced Concepts

**Goal** — Compare Bayesian mixtures and likelihood-based alerts.

## A cap instead of a fixed active count

GaussianMixture fits a specified number of components by likelihood. BayesianGaussianMixture uses priors and variational inference. It approximates the posterior over latent assignments and parameters with a tractable family and optimizes a lower bound on the log evidence. The component limit still matters.

[The example](../../sklearn/library.py) sets a cap of eight. In [the fitted weights](../../outputs/library.json), three exceed 0.3 and the rest fall below 0.003. A threshold of 0.01 would count three active components in this run. Vary the concentration prior, seed and cap before treating that count as robust.

## Membership and typicality

Suppose two components contribute densities 0.000099 and 0.000001. The first posterior is 99% but total density is only 0.0001. For unusual observations use low score_samples values, with a threshold chosen on separate calibration data. A remote point can have a clear winner.

## When EM struggles

- K-Means initialization often gives separated centers. Try different seeds when overlap is strong.
- Use log-sum-exp for normalization and a Cholesky solve for quadratic forms.
- With many features, compare a diagonal fit and PCA. A full covariance in 100 dimensions needs 5,050 values per component.
- Narrow spikes can dominate likelihood. Check variance floors, validation scores and effective counts.

**Exercise.** In the posterior notebook change the remote coordinates. Can you increase the winning posterior while making the observation less typical?

[Previous lesson](../08_Model_Selection/README.md) · [Module guide](../../README.md) · [Next lesson](../10_Data_Preprocessing/README.md)
