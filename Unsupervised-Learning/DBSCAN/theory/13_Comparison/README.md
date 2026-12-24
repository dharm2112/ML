# 13 · Comparison

**Goal** — Compare six clustering methods on curved groups.

![The same 300 points under two models](../../outputs/visualizations/moons.png)

K-Means divides the plane by distance to two centers. The boundary is a straight perpendicular bisector. Each crescent wraps around the other, so a single line cannot separate them. DBSCAN follows a chain of nearby cores around each curve. It works here because the chosen radius is small enough to keep the arcs separate.

| Model | What determines membership | Two-moons ARI |
|---|---|---:|
| DBSCAN | Connected core neighborhoods at ε=0.18 | 1.000 |
| K-Means | Nearest of two centers | 0.247 |
| Agglomerative Ward | Greedy increases in squared error | 0.517 |
| Gaussian mixture | Most probable of two fitted Gaussian components | 0.498 |
| OPTICS | Reachability ordering with a DBSCAN cut at 0.18 | 1.000 |
| HDBSCAN | Stability in a density hierarchy with minimum cluster size 15 | 1.000 |

These are [one seeded experiment](../../outputs/experiments.json). OPTICS deliberately uses the DBSCAN extraction rule, so matching is expected here. Try OPTICS or HDBSCAN when densities vary, a mixture for soft assignments, hierarchical clustering for nested partitions and K-Means for fast assignment to compact groups. Choose DBSCAN when a local radius has a useful meaning and leaving points unassigned is acceptable.

## Practice

What would happen if a sufficiently dense bridge connected the two crescents?

[Module guide](../../README.md) · [Previous lesson](../12_Production/README.md) · [Next lesson](../14_Interview_Questions/README.md)
