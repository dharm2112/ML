# 7 · Evaluation Metrics

**Goal** — Evaluate clusters and noise separately.

Open the notebook [evaluation](evaluation.ipynb).

First report cluster count, noise count and coverage. The [evaluation code](../../sklearn/experiments.py) excludes −1 from internal metrics. It returns null when fewer than two groups survive or every retained point is a singleton.

| Metric | Interpretation |
|---|---|
| Silhouette | (b−a)/max(a,b), comparing mean own-group distance with the best other group. Higher is better |
| Davies–Bouldin | Average worst scatter relative to centroid separation. Lower is better |
| Calinski–Harabasz | Between-group dispersion relative to within-group dispersion, adjusted for degrees of freedom. Higher is better |
| Adjusted Rand index | Pairwise agreement corrected for chance |
| Normalized mutual information | Shared information between partitions, invariant to label names |
| Homogeneity | Does each cluster contain only one reference class? |
| Completeness | Are members of each class kept together? |

The last four require a second partition. Here external scores include noise as one predicted category. This convention can make unrelated outliers count as grouped together. State it explicitly and compare retained-only scores where appropriate.

On two moons, DBSCAN recovered the known partition with ARI 1 and silhouette 0.331. K-Means scored ARI 0.247 and silhouette 0.488. The compact split scored better geometrically while cutting across the true arcs. Without reference labels, review plots, coverage and stability under small perturbations.

## Practice

Explain why a run with every point labeled noise should have an undefined silhouette.

[Module guide](../../README.md) · [Previous lesson](../06_Hyperparameter_Tuning/README.md) · [Next lesson](../08_Advanced_Concepts/README.md)
