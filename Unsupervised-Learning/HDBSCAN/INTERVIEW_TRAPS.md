# HDBSCAN interview traps

## 1. Does stability prove that groups will repeat next month?

Stability measures point lifetimes within one hierarchy. Test repeatability by refitting on overlapping samples or time windows and measuring co-assignment on shared observations.

**Follow-up.** Would matching integer labels prove agreement? IDs can be permuted. Compare overlap and noise masks.

## 2. Does raising minimum cluster size only prune small branches?

Only if you hold the density settings fixed. The package defaults min_samples to min_cluster_size. Changing both can alter the whole graph.

**Follow-up.** Which experiment isolates pruning? Fix k, metric, data and scaling before varying size.

## 3. Is silhouette 0.82 always better than 0.71?

Check coverage. In the [experiment](outputs/comparison.csv) the higher score excludes over 40% of observations. Compare coverage, shapes and external agreement together.

**Follow-up.** What if only one cluster remains? Leave silhouette undefined.

## 4. Is a point with strength 0.9 safe from fraud?

Strength measures membership in the chosen group. Coordinated suspicious transactions can form a dense cluster. Even GLOSH gave zero hits in this sample's top 15.

**Follow-up.** How do you assess a daily review limit? Measure precision and recall at that budget on a later labeled window.

## 5. Can approximate prediction learn a new region?

The fitted hierarchy stays fixed even when many similar points arrive together. Track rejections and periodically compare with a fresh offline fit.

**Follow-up.** What must travel with the model? The original feature definitions, fitted transforms, prediction cache and version.

[50 questions](theory/14_Interview_Questions/README.md) · [Module guide](README.md)
