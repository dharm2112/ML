# 8 · Construct the tree

At each node, accumulate parent G and H, then scan features. A sorted scan moves equal values together, accumulating left statistics. Subtract those from the parent for the right child. Discard children below the Hessian minimum and compare positive improvements. Greedy search optimizes the next split, with no guarantee of the globally best tree.

| Method | Candidate generation | Cost to consider |
|---|---|---|
| exact | Enumerate distinct ordered boundaries | Sorting and repeated scans of observed values |
| approx | Recompute weighted candidate summaries per tree | Sketch construction plus histogram scans |
| hist | Reuse feature cuts and accumulate node histograms | Smaller candidate set, bin memory and possible resolution loss |

[The split lab](../10_Quantile_Sketch_and_Histogram/splits.py) creates 60 ordered values with a target change at 6.2. Exact selected 6.186. Both four-bin alternatives selected 4.915. Coarser boundaries can change the fitted partition. The exact midpoint and the next observed value can also represent identical training partitions but route new points differently.

**Growth** determines which candidate node to expand. Depthwise prioritizes shallow nodes. Lossguide prioritizes reduction in loss, so one branch may grow much deeper. Stop at a depth or leaf budget, insufficient child mass, or insufficient gain. Pruning removes branches whose improvement fails the required threshold. Supported options depend on [the tree method](https://xgboost.readthedocs.io/en/stable/treemethod.html).

## Practice

Run with 4, 8 and 32 bins. Record the first split, both leaf outputs and the training error. Compare with the cutoff selected by exhaustive scanning.

[Course guide](../README.md) · [Next lesson](../09_Sparsity_Aware_and_Missing_Values/lesson.md)
