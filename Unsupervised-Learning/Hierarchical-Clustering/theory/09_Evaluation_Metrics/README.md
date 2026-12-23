# 9 · Evaluation Metrics

**Goal** — Evaluate the tree and its flat partitions.

Open the notebook [evaluation](evaluation.ipynb).

A tree can represent distances faithfully even when a particular cut separates points poorly. Use different diagnostics for those two questions.

| Scope | Metric | How to read it |
|---|---|---|
| Partition | Silhouette | (b−a)/max(a,b), where a is mean within-group distance and b is the smallest mean distance to another group. Higher is better. |
| Partition | Davies–Bouldin | Average worst ratio of within-group spread to centroid separation. Lower is better. |
| Partition | Calinski–Harabasz | Between scatter per degree of freedom divided by within scatter per degree of freedom. Higher is better. |
| Whole tree | Cophenetic correlation | Pearson correlation of original pair distances with first shared merge heights |
| External labels | Adjusted Rand index | Pair agreement corrected for chance. Identical partitions give 1. |
| External labels | Normalized mutual information | Shared information between partitions on a normalized scale. Invariant to label names. |

For A in AB versus CD, a=2 and b=(7+10)/2=8.5. The silhouette is about 0.765. The cophenetic distance between A and C is 7.5 because their first common group is the root. It stays 7.5 even if the cut changes.

The [five-group Ward result](../../outputs/experiments.json) has silhouette 0.554, Davies–Bouldin 0.578, Calinski–Harabasz 244.41 and cophenetic correlation 0.721. DB and CH in the report use Euclidean features even for Manhattan partitions. Iris species enter only after fitting. ARI and NMI there were 0.615 and 0.675.

## Practice

Why should customer IDs never serve as ground truth for ARI?

[Module guide](../../README.md) · [Previous lesson](../08_Dendrogram/README.md) · [Next lesson](../10_Advanced_Concepts/README.md)
