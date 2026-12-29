# 07 Evaluation Metrics

**Goal** — Compare agreement, geometry and coverage.

## Score the rows you claim to cover

Compute coverage first. Of 500 examples, HDBSCAN assigns 490. Noise is 100 × 10/500 = 2%. Report four groups after removing −1 from the label set.

| Measure | How to read it |
|---|---|
| Silhouette | For within-group mean distance a and nearest other-group mean b, (b−a)/max(a,b) rewards separation. Higher is better. |
| Davies–Bouldin | Mean worst similarity to another group using scatter relative to center distance. Lower is better. |
| Calinski–Harabasz | Between-group dispersion relative to within-group dispersion, adjusted by degrees of freedom. Higher is better. |
| ARI | Chance-adjusted agreement of point pairs. A perfect partition scores 1 even after renaming. |
| NMI | Shared information normalized by partition entropies. Higher means more agreement. |
| Persistence | Within-fit evidence that a selected branch lasts across density levels. |

[Evaluation code](../../sklearn/experiments.py) excludes noise for the first three scores and leaves them blank unless there are at least two groups and fewer groups than retained rows. DB and CH use Euclidean centroids even in the Manhattan experiment. Curved groups may score poorly. ARI and NMI include every row and treat rejected rows as one predicted class. Use them when reference labels exist.

**Check.** OPTICS achieves silhouette 0.818 versus HDBSCAN's 0.712 but leaves 40.4% out. Explain why these two scores measure different subsets.

[Open the notebook](metrics.ipynb)

[Previous lesson](../06_Hyperparameter_Tuning/README.md) · [Module guide](../../README.md) · [Next lesson](../08_Advanced_Concepts/README.md)
