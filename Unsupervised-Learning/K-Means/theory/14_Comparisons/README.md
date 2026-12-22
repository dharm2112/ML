# 14 · Comparisons

**Goal** — Compare clustering families.

| Method | How it differs | When to try it |
|---|---|---|
| K-Means++ | A seeding strategy for K-Means | Poor or unstable starting centers |
| Hierarchical | Merge groups or recursively divide them | Nested structure and dendrograms |
| DBSCAN | Connect dense neighborhoods and mark noise | Curved groups with a useful radius |
| OPTICS | Order points by reachability across densities | Explore a range of neighborhood scales |
| Gaussian mixture | Fit probabilistic components with covariance | Elliptical overlap and soft assignments |
| K-Medoids | Choose actual records as representatives | Dissimilarities or a need for real exemplars |
| Mean Shift | Follow density modes controlled by bandwidth | Small data with unknown mode count |

The [two-moons exercise](../../sklearn/experiments.py) uses 300 points with two curved groups. K-Means produced adjusted Rand index 0.247. DBSCAN at radius 0.18 recovered the generated groups with ARI 1. OPTICS in this configuration marked 89 rows as noise. The report treats noise as a shared label when computing ARI. Parameters and noise handling affect the comparison.

Use K-Means when Euclidean similarity is meaningful, compact groups are useful and fast out-of-sample assignment matters. Density-based methods often need an additional policy for new points.

## Practice

Which method would you try for overlapping elliptical groups, and how would you validate it?

[Module guide](../../README.md) · [Previous lesson](../13_Production/README.md) · [Next lesson](../15_Interview_Questions/README.md)
