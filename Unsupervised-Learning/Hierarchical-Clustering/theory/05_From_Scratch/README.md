# 5 · From Scratch

**Goal** — Build a tree with NumPy.

Open the notebook [numpy tree](numpy_tree.ipynb).

Run `python from-scratch/hierarchy.py`. The [code](../../from-scratch/hierarchy.py) holds active node sizes and means in one dictionary and pair distances in another. Every iteration removes two active IDs, inserts one new ID and updates only pairs involving that new cluster.

| Step | Left | Right | Height | Size | New ID |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 1 | 2 | 2 | 4 |
| 1 | 2 | 3 | 3 | 2 | 5 |
| 2 | 4 | 5 | 7.5 | 4 | 6 |

A linkage matrix stores the four middle columns. Row i creates node n+i. To get two groups, replay the first two rows. The result is [0,0,1,1]. At height 4 the same two merges are eligible.

The code scans all active pairs for clarity. The [reference experiment](../../sklearn/experiments.py) uses 18 seeded continuous observations to avoid exact ties. It compares each merge with SciPy and tests the supported scikit-learn methods. The [tests](../../production/tests/test_hierarchy.py) cover duplicate points, inversion, invalid metrics and every cluster count.

## Practice

Change the method to complete. Which row of the four-customer linkage matrix changes?

[Module guide](../../README.md) · [Previous lesson](../04_Linkage_Methods/README.md) · [Next lesson](../06_Scikit_Learn/README.md)
