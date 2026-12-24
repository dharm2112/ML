# 6 · Hyperparameter Tuning

**Goal** — Choose ε and MinPts together.

Open the notebook [k distance](k_distance.ipynb).

Choose the feature representation and metric first. Start with a plausible minimum local support. With MinPts=5, explicitly query each training point against the fitted neighbors index so the point itself counts. Sort the distance to the fifth returned row. Equivalently use the fourth other neighbor when self is excluded.

![K-distance graph and noise fraction](../../outputs/visualizations/selection.png)

A bend suggests a range to try. It cannot certify an optimal radius. At ε=0.35 exactly 153 of 200 standardized mall rows have a fifth distance no larger than the cutoff. Those are the core points.

| ε at MinPts 5 | Groups | Noise | Interpretation |
|---:|---:|---:|---|
| 0.18 | 5 | 95 | Tight groups with almost half the data excluded |
| 0.35 | 6 | 23 | Exploratory choice for the customer exercise |
| 0.45 | 3 | 11 | Several groups have connected |

Increasing ε adds edges and can create new groups before connecting existing ones. Increasing MinPts with ε fixed can demote cores and break chains. Compare [40 settings](../../outputs/experiments.json) using coverage, separation, stability and the smallest useful group size. Retune after scaling changes.

## Practice

Why could selecting the largest silhouette alone favor ε=0.18?

[Module guide](../../README.md) · [Previous lesson](../05_Scikit_Learn/README.md) · [Next lesson](../07_Evaluation_Metrics/README.md)
