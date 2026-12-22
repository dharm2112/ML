# 4 · From Scratch

**Goal** — Implement K-Means with NumPy.

Open [kmeans numpy](kmeans_numpy.ipynb) in JupyterLab.

Run `python from-scratch/lloyd.py`. The [implementation](../../from-scratch/lloyd.py) generates 150 points with a fixed seed. Read squared → seed → update → fit → predict.

Broadcasting X[:,None,:] against centers[None,:,:] creates n×K×d differences. Square and sum over features for an n×K matrix. Argmin over centers gives n labels. The sum of row minima is inertia. Group means have shape K×d.

The implementation supports random and D² seeding, repeated starts, empty-cluster repair, fit, predict and fit_predict. The winning run retains all center snapshots. Memory use grows with the trace and the broadcast temporary, so use batches for large data.

![Every center update](../../outputs/visualizations/iterations.png)

The initial centers and each update are plotted, including the final unchanged step. The NumPy and [scikit-learn comparison](../../sklearn/experiments.py) start from the same centers. Both finish near 165.3975 with adjusted Rand index 1. This verifies the partition even if label numbers differ.

## Practice

Force one iteration. Check that predict on the training rows still matches labels_.

[Module guide](../../README.md) · [Previous lesson](../03_Internal_Working/README.md) · [Next lesson](../05_Scikit_Learn/README.md)
