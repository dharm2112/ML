# 4 · From Scratch

**Goal** — Implement DBSCAN from scratch.

Open the notebook [numpy dbscan](numpy_dbscan.ipynb).

Run `python from-scratch/density.py` from DBSCAN. Open [the NumPy code](../../from-scratch/density.py) and follow these functions.

| Function | Responsibility |
|---|---|
| distances | Subtract a query row and compute one norm per row |
| neighbors | Return row indices with distance ≤ ε |
| visit | Record the visit and test the core count |
| expand | Grow a cluster with a queue and a set of queued IDs |
| fit | Validate the matrix, scan rows and retain role masks |
| fit_predict | Return labels after fitting |

The teaching code uses −2 while a row is unassigned and −1 for noise. Final labels are [0,0,0,0,1,1,1,−1]. core_sample_indices_ is [1,2,5]. Index 5 refers to coordinate 8. Do not confuse array indices with positions on the road.

The [reference check](../../sklearn/experiments.py) generates 300 two-moon observations and compares labels and core indices with scikit-learn. This implementation is unweighted and uses on-demand searches. Enable trace only on small examples because every snapshot copies two arrays.

## Practice

Set MinPts to 4. Verify why all eight observations now become noise.

[Module guide](../../README.md) · [Previous lesson](../03_Internal_Working/README.md) · [Next lesson](../05_Scikit_Learn/README.md)
