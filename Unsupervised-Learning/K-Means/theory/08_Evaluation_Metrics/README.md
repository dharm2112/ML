# 8 · Evaluation Metrics

**Goal** — Separate internal quality from external agreement.

Internal scores use features and assignments. Compare them on the same representation and scale. For the mall at five groups the [report](../../outputs/mall.json) gives inertia 65.57, silhouette 0.555, Davies–Bouldin 0.572 and Calinski–Harabasz 248.65.

| Metric | Interpretation | Preference |
|---|---|---|
| Inertia | Sum of squared distances to assigned means | Lower at fixed K |
| Silhouette | Own-group cohesion versus nearest competing group | Higher |
| Davies–Bouldin | For each cluster take its worst ratio of combined scatter to center separation, then average | Lower |
| Calinski–Harabasz | Between scatter divided by K−1 over within scatter divided by n−K | Higher |

When trusted labels exist, evaluate agreement after fitting. The [Iris experiment](../../sklearn/experiments.py) never supplies species to K-Means.

| External metric | Question |
|---|---|
| Homogeneity | Does each predicted cluster contain one class? |
| Completeness | Do members of each class stay together? |
| V-measure | What is the harmonic mean of the two? |
| Adjusted Rand index | How well do same-group pair decisions agree after chance correction? |
| Normalized mutual information | How much class information do clusters retain on a normalized scale? |

Renumbering clusters preserves these scores. A separate cluster per point can give perfect homogeneity and poor completeness. An all-in-one partition reverses that trade-off. ARI can be negative. NMI is not chance-adjusted.

## Practice

Why is direct classification accuracy against arbitrary cluster IDs misleading?

[Module guide](../../README.md) · [Previous lesson](../07_Optimal_K_Selection/README.md) · [Next lesson](../09_Preprocessing/README.md)
