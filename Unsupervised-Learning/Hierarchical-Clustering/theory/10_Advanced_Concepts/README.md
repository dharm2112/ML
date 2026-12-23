# 10 · Advanced Concepts

**Goal** — Reason about scale, outliers and divisive trees.

## Cost before fitting

For n rows a condensed array stores n(n−1)/2 distances. At n=50,000, eight-byte floats require 9,999,800,000 bytes, about 9.31 GiB, before work arrays. The full matrix costs about twice that. The [NumPy implementation](../../from-scratch/hierarchy.py) also forms an n×n×d temporary and scans active pairs at every step. Its merge loop costs O(n³) for fixed dimension. Keep it for small examples.

SciPy documents quadratic time for its optimized single, complete, average and Ward routines and cubic time for centroid. Its dense implementations need quadratic memory. For large data, cluster a representative sample or summarize rows with microclusters. Weighting, geometry and merge order can change under compression. A sparse neighborhood graph may help when it encodes meaningful local relationships.

## Explore a top-down alternative

Start with the whole dataset. Select the current group with largest squared error, apply a two-way split and repeat until the desired count is reached. Bisecting K-Means is one divisive example. Reversing an agglomerative merge log is a way to display the same tree, whereas independent top-down optimization can produce a different hierarchy.

Single linkage can join groups through a chain of outliers. Complete linkage responds to extreme pairs. Inspect suspicious rows and compare resampled fits. In high dimensions remove irrelevant features, try PCA for dense numeric inputs or truncated SVD for sparse text, and compare results in the original representation.

## Practice

How many unique distances must be stored for 10,000 rows? What changes if the work is limited to a sparse graph?

[Module guide](../../README.md) · [Previous lesson](../09_Evaluation_Metrics/README.md) · [Next lesson](../11_Visualization/README.md)
