# 7 · Evaluation Metrics

**Goal** — Evaluate a partition without hiding noise.

The [evaluation function](../../sklearn/experiments.py) reports group count, noise count and coverage before any internal scores. It excludes −1 for internal metrics. If fewer than two groups remain, or every assigned row is a singleton, the corresponding scores are null.

| Measure | Question |
|---|---|
| Silhouette | Is each point closer on average to its own group than the nearest other group? Higher is better. |
| Davies–Bouldin | How large is within-group scatter relative to center separation? Lower is better. |
| Calinski–Harabasz | How large is adjusted between-group dispersion relative to within-group dispersion? Higher is better. |
| Adjusted Rand index | Do pairs agree across partitions after chance correction? |
| Normalized mutual information | How much normalized information do two partitions share? |
| Homogeneity | Does each output group contain a single reference class? |
| Completeness | Do members of each reference class stay together? |

The last four require reference labels or a second partition. Our synthetic comparison includes all rows and treats −1 as one predicted category. That convention can reward rejecting an entire true group. DBSCAN at 0.2 scored ARI 0.975 while discarding 82 of 240 rows. It found only two ordinary groups.

On customer data, Xi assigned 87 of 200 rows. Its silhouette of 0.667 applies only to those 87. If every customer must receive a segment, the 43.5% coverage is a major limitation.

## Practice

For a point with within-group distance 2 and nearest other-group distance 5, compute (b−a)/max(a,b). Why is a score alone insufficient?

[Module guide](../../README.md) · [Previous lesson](../06_Hyperparameter_Tuning/README.md) · [Next lesson](../08_Advanced_Concepts/README.md)
