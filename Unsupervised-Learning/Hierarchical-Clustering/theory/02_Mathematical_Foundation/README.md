# 2 · Mathematical Foundation

**Goal** — Measure pairwise separation.

Open the notebook [distances](distances.ipynb).

A metric compares two observations. Linkage compares two groups of observations. First decide what a meaningful difference between rows should be.

For points x and y, Minkowski distance is $(\sum_j |x_j-y_j|^p)^{1/p}$ with p ≥ 1. Taking p=1 gives Manhattan distance, the sum of absolute differences. Taking p=2 gives Euclidean distance, the straight-line length.

From (0,0) to (3,4), Euclidean distance is √(9+16)=5 and Manhattan distance is 7. The point (6,0) is 6 units away in either metric. Changing the metric changes which neighbor is closer.

## Build the distance matrix

For our one-dimensional customers, all three distance choices above reduce to absolute differences.

| | A=0 | B=2 | C=7 | D=10 |
|---|---:|---:|---:|---:|
| A | 0 | 2 | 7 | 10 |
| B | 2 | 0 | 5 | 8 |
| C | 7 | 5 | 0 | 3 |
| D | 10 | 8 | 3 | 0 |

The diagonal is zero and distances are symmetric. Search only the upper triangle. Four points give 4×3/2=6 unique pairs. Their condensed representation in row order is [2,7,10,5,8,3]. A large-unit feature can dominate every distance, so check scaling before forming the matrix.

## Practice

Compute the distances from (1,2) to (4,6). Which entry would you exclude when searching for the closest distinct pair?

[Module guide](../../README.md) · [Previous lesson](../01_Introduction/README.md) · [Next lesson](../03_Internal_Working/README.md)
