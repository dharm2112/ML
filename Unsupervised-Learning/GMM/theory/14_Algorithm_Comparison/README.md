# 14 Algorithm Comparison

**Goal** — Choose a clustering method for a concrete problem.

## Start from the decision

| Method | Shape or structure | Membership and noise | Choose it when |
|---|---|---|---|
| K-Means | Voronoi cells around K centers | Nearest center, every row assigned | You need compact groups and simple prototypes |
| Agglomerative | Merge tree defined by linkage | Hard groups at a cut | A nested grouping or merge history matters |
| DBSCAN | Connected dense neighborhoods | Explicit noise | One distance radius has domain meaning |
| OPTICS | Reachability ordering | Extract groups and noise at chosen levels | You want to examine density valleys |
| HDBSCAN | Stable density branches | Strengths plus noise | Unequal densities and irregular shapes matter |
| GMM | K elliptical density components | Normalized posterior over all components | Overlap or generative density matters |
| Bayesian GMM | Mixture with priors and a component cap | Soft assignments with some weights often tiny | You want shrinkage and can check prior sensitivity |

With equal weights and a shared spherical variance, maximizing a Gaussian posterior picks the nearest mean. K-Means updates centers with hard assignments. EM normally lets each observation contribute to several centers.

HDBSCAN can leave a customer unassigned. A standard GMM always distributes a full unit of posterior mass, even for a distant customer. Use a separate density rule if you need rejection.

**Practice.** Choose a model for two interlocking crescents, then for two overlapping ellipses. Density connectivity can trace the crescents. A full Gaussian mixture can describe the tilted ellipses with fewer components. Compare [previous modules](../../../README.md) before deciding.

[Previous lesson](../13_Production_ML/README.md) · [Module guide](../../README.md) · [Next lesson](../15_Interview_Questions/README.md)
