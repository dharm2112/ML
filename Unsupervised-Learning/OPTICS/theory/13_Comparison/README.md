# 13 · Comparison

**Goal** — Compare algorithms and two extraction methods.

![Fixed radius and Xi on identical data](../../outputs/visualizations/comparison.png)

The [experiment](../../sklearn/experiments.py) generates 240 observations in three groups of unequal density. Labels are held out for evaluation. Gray points are noise.

| Model | Groups | Noise | ARI |
|---|---:|---:|---:|
| OPTICS Xi | 3 | 32 | 0.874 |
| OPTICS fixed cut 0.8 | 2 | 6 | 0.535 |
| DBSCAN 0.8 | 2 | 5 | 0.540 |
| DBSCAN 0.2 | 2 | 82 | 0.975 |
| HDBSCAN | 3 | 2 | 0.988 |
| K-Means | 3 | 0 | 0.939 |
| Ward hierarchy | 3 | 0 | 1.000 |

K-Means and Ward were given the true count. HDBSCAN selects stable groups in a density hierarchy. OPTICS provides an ordering for inspection and repeated extraction. DBSCAN is simpler when one meaningful radius exists. For new rows, K-Means offers direct assignment to saved centers.

Xi detects relative changes. A fixed cut scans the ordering at one absolute scale. The latter need not reproduce direct DBSCAN exactly because earlier noise rows may remain unassigned. Compare the six versus five noise rows at radius 0.8. Each result reflects a particular dataset and configuration.

## Practice

Why does the apparently strong ARI at radius 0.2 deserve skepticism?

[Module guide](../../README.md) · [Previous lesson](../12_Production/README.md) · [Next lesson](../14_Interview_Questions/README.md)
