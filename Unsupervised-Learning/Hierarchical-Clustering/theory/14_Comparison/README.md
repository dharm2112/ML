# 14 · Comparison

**Goal** — Select a clustering family for a new problem.

| Choice | How it works | When to investigate |
|---|---|---|
| Agglomerative hierarchy | Merge groups greedily | Nested relationships and several cuts |
| Divisive hierarchy | Split larger groups recursively | Start with broad divisions and refine them |
| K-Means | Alternate assignments and means at a chosen K | Large compact groups and native assignment to centers |
| DBSCAN | Connect dense neighborhoods, allowing noise | Curved groups and outliers at an appropriate density scale |
| Gaussian mixture | Estimate component distributions and posterior probabilities | Overlapping elliptical groups and soft membership |

With noisy bridges, compare single linkage against complete linkage. With document vectors, average cosine linkage is a sensible starting point. With standardized income and spending, Ward directly controls the incremental cost in squared error. Complete linkage uses the worst pair. It can delay a merge because of one extreme observation.

For an apples-to-apples comparison, reuse the [K-Means customer data](../../../K-Means/datasets/README.md), preprocessing and candidate counts. The two examples both choose five groups. Their labels and group sizes can still differ. Compare co-membership and profiles before treating similar silhouette scores as the same solution.

## Practice

Which algorithm would you start with for a product taxonomy, and which for overlapping customer groups requiring probabilities?

[Module guide](../../README.md) · [Previous lesson](../13_Production/README.md) · [Next lesson](../15_Interview_Questions/README.md)
