# 15 Interview Questions

**Goal** — Rehearse 50 questions with worked answers.

Try answering before reading the second column. Then tackle the [five follow-ups](../../INTERVIEW_TRAPS.md).

## Probability

| Question | Short answer |
|---|---|
| 1. What is a GMM? | A weighted sum of Gaussian densities with one hidden source per observation. |
| 2. What is a mixing coefficient? | The prior chance of drawing a particular source. |
| 3. Why must weights sum to one? | Each component integrates to one, so the mixture integrates to the sum of its weights. |
| 4. Can a PDF exceed one? | Yes. Probability comes from integrating density over a region. |
| 5. What does a mean vector describe? | The expected value of each feature in the component. |
| 6. What is a covariance matrix? | Diagonal entries are variances and off-diagonal entries measure joint variation. |
| 7. What does the determinant control? | The volume factor used to normalize a multivariate density. |
| 8. What is precision? | Inverse covariance, used to weight feature displacements. |
| 9. Why Mahalanobis distance? | It expresses displacement relative to a component's spread and correlation. |
| 10. Does a component equal a class? | A single class can need several Gaussians to describe its shape. |

## EM

| Question | Short answer |
|---|---|
| 11. Why use EM? | The unknown source IDs couple parameters inside a log of a sum. |
| 12. What does the E-step compute? | Posterior expectations of hidden source indicators at current parameters. |
| 13. What does the M-step optimize? | The expected complete-data log-likelihood with responsibilities fixed. |
| 14. How do you calculate responsibility? | Divide one weighted density by the sum of all weighted densities. |
| 15. Contributions are 0.02 and 0.08. What are the shares? | 0.2 and 0.8. |
| 16. What is an effective count? | The sum of one component's responsibilities over rows. |
| 17. How do you update a mean? | Divide the responsibility-weighted sum of observations by the effective count. |
| 18. Why center on the new mean? | It maximizes the fixed-responsibility objective before the covariance update. |
| 19. Why divide by the effective count instead of subtracting one? | This is a maximum likelihood update rather than a sample bias correction. |
| 20. Can exact EM decrease likelihood? | Exact maximization preserves or improves it. Regularization and rounding can affect observed changes. |

## Covariance and optimization

| Question | Short answer |
|---|---|
| 21. What are the four covariance choices? | Spherical, diagonal, tied and full. |
| 22. Can spherical boundaries curve? | Yes, when variance differs by component. |
| 23. Why does tied covariance give linear boundaries? | Shared quadratic terms cancel in pairwise log score differences. |
| 24. How many covariance terms for full K=3 and d=2? | Three unique terms per component give nine. |
| 25. What causes singular covariance? | Redundant features, insufficient support or a collapsing component. |
| 26. What does reg_covar do? | Adds a constant to each covariance diagonal. |
| 27. What does n_init change? | How many starts compete on the training objective. |
| 28. Can convergence prove global optimality? | No. Several stationary solutions can exist. |
| 29. What does tol control? | The stopping tolerance on the average objective change. |
| 30. Why use log-sum-exp? | Tiny individual densities can round to zero in ordinary arithmetic. |

## Model selection

| Question | Short answer |
|---|---|
| 31. What does score_samples return? | One log mixture density per observation. |
| 32. What does score return? | The sample mean of those log densities. |
| 33. What does predict_proba return? | A row of posterior shares for every observation. |
| 34. How do you derive hard labels? | Choose the index of the largest share in each row. |
| 35. What is AIC? | Twice the parameter count minus twice total log-likelihood. |
| 36. What is BIC? | Parameter count times log sample size minus twice total log-likelihood. |
| 37. Why can training likelihood favor excessive K? | Extra components increase flexibility and can collapse onto individual observations. |
| 38. How do you use silhouette? | Evaluate hard labels with two or more groups and fewer groups than rows. |
| 39. Why compare ARI and NMI? | They measure agreement with a reference using pairs and shared information respectively. |
| 40. How does a Bayesian mixture differ? | It uses priors and approximate posterior inference over parameters and assignments. |

## Applications and monitoring

| Question | Short answer |
|---|---|
| 41. When does GMM choose the nearest mean? | With equal weights and identical spherical covariance. |
| 42. When prefer HDBSCAN? | Irregular dense regions and explicit noise are important. |
| 43. Can high confidence coexist with low density? | Yes. One tiny contribution can dominate even smaller alternatives. |
| 44. How do you flag unusual observations? | Calibrate a low log-density cutoff on separate representative data. |
| 45. Why avoid comparing raw densities after rescaling? | Changing units changes density by a volume factor. |
| 46. How do you handle high-dimensional images? | Compare PCA and diagonal models using validation and visual inspection. |
| 47. Why save preprocessing? | The learned parameters assume the original fitted coordinate system. |
| 48. Can component IDs change after retraining? | Yes. Align components before comparing trends. |
| 49. How do you detect unstable covariance? | Check small eigenvalues, high condition numbers and effective counts. |
| 50. How do you monitor new batches? | Track mean log density, posterior shares, missingness and serving latency together. |


[Previous lesson](../14_Algorithm_Comparison/README.md) · [Module guide](../../README.md)
