# 6 · Hyperparameter Tuning

**Goal** — Separate ordering parameters from extraction parameters.

Open the notebook [cuts](cuts.ipynb).

| Parameter | Effect |
|---|---|
| min_samples | Local support including self. Also controls how many non-steep points Xi tolerates |
| max_eps | Upper bound for neighborhood search. A small cap can fragment sparse regions |
| metric and p | Geometry and Minkowski exponent |
| algorithm and leaf_size | Neighbor search backend and tree leaf size |
| n_jobs | Parallel work where the neighbor search supports it |
| cluster_method | Choose xi for relative changes or dbscan for a fixed-radius cut |
| eps | Radius for DBSCAN-style extraction, no larger than max_eps |
| xi | Required relative steepness for Xi candidates |
| min_cluster_size | Minimum accepted Xi group size, as a count or supported fraction |

Choose features and units first. Then fit a graph for each candidate min_samples and max_eps. Changing these can change the ordering. Reuse a graph to examine different Xi values, minimum sizes or fixed cuts.

The [sweep](../../sklearn/experiments.py) uses three support counts, two caps, three Xi values and three sizes. Six graph fits give 54 evaluated partitions. On the standardized mall data at m=8, unlimited cap and size 15, both Xi 0.03 and 0.05 gave three groups and 113 noise rows. Xi 0.10 gave two groups and 149 noise rows.

Check coverage, cluster sizes and stability alongside scores. Higher steepness can remove a shallow valley, but the resulting flat group count need not change monotonically.

## Practice

How many new graph fits are needed to try four additional cut radii below an existing cap?

[Module guide](../../README.md) · [Previous lesson](../05_Scikit_Learn/README.md) · [Next lesson](../07_Evaluation_Metrics/README.md)
