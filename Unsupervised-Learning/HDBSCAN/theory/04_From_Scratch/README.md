# 04 From Scratch

**Goal** — Build and check each step in NumPy.

Open [density.py](../../from-scratch/density.py) alongside the previous lesson. Each dictionary key above the original point IDs represents a merge. The root has ID 12 for seven points.

| Function | Inspect | Independent check |
|---|---|---|
| distances | Pairwise matrix, kth distance and weighted graph | SciPy cdist and sklearn neighbors |
| prim | Sorted (weight, start, end) tuples | SciPy total weight and package MST |
| hierarchy | Point lists and split levels | SciPy single linkage |
| condense | Birth, exit times and child IDs | Package condensed tree |
| fit | Selected branches and noise | ARI plus exact noise mask |

The key implementation detail is retaining a branch's identity after a small child peels off. Recording a new birth here would erase part of its stability. The exit dictionary counts each point once per branch.

Run `python from-scratch/density.py`. The [generated scatter](../../outputs/visualizations/scratch.png) uses a second dataset. Try changing k to 2 on the line. The edge to 40 now costs 25.

**Scope.** This teaching version uses finite distinct Euclidean rows, integer parameters, alpha 1 and no root selection. Ties can produce different valid trees. The dense pairwise difference array uses O(n²d) temporary memory. Keep examples small.

[Open the notebook](check.ipynb)

[Previous lesson](../03_Mathematics/README.md) · [Module guide](../../README.md) · [Next lesson](../05_Library_Implementation/README.md)
