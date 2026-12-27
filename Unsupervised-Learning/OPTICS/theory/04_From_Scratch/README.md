# 4 · From Scratch

**Goal** — Build the ordering and extract clusters in NumPy.

Open the notebook [heap](heap.ipynb).

Run `python from-scratch/ordering.py` from OPTICS. The [implementation](../../from-scratch/ordering.py) uses NumPy for distances and Python’s heapq for seed management.

| Code | What to inspect |
|---|---|
| distances | Compute one Minkowski distance per row |
| Ordering.fit | Validate features and initialize processed flags, core distances, reachability and predecessors |
| np.partition | Get the m-th distance at zero-based index m−1 without fully sorting |
| heappush | Record a better route without removing the old heap entry |
| Ordering.extract | Read the order once and return labels in input order |

## Fixed-radius extraction

Choose ε≤max_eps. At each position, if reachability exceeds ε and core distance is at most ε, begin a group. If both distances exceed ε, label the row −1. Otherwise continue the current group. Equality is included.

At ε=5 the labels in original row order are [0,1,0,0,1,1,−1]. At ε=3 row 1 cannot start a group. Row 4 can, and row 5 follows it. Row 1 remains noise because the scan does not revisit earlier rows. Direct DBSCAN can recover it as a border point.

The scratch class implements the ordering and fixed-radius extraction. The [library experiment](../../sklearn/experiments.py) handles Xi extraction and checks core distances, reachability, ordering and labels against scikit-learn on two datasets.

## Practice

Change max_eps to 3. Which edges disappear and why can you no longer request a cut of 5?

[Module guide](../../README.md) · [Previous lesson](../03_Internal_Working/README.md) · [Next lesson](../05_Scikit_Learn/README.md)
