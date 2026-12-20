# 11 · Leafwise Tree Construction

**Goal** — Enforce a leaf budget.

Start with a root leaf. Cache its best admissible split. Remove the highest-gain candidate, create two children and compute their candidates. Unchanged siblings retain their cached proposals. Each expansion adds one leaf.

A tree with seven leaves requires six splits. With a depth cap of two, at most four leaves fit even when num_leaves is seven. Conversely, four leaves can form a chain of depth three. Minimum child support and nonpositive improvement can stop growth earlier.

## Check the calculation

```python
print(min(7, 2**2))
```

Four is an upper bound, not a required size.

[Explore the implementation](../../from-scratch/histogram.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Why does the NumPy example stop after one split with three leaves allowed?

[Module guide](../../README.md) · [Previous lesson](../10_EFB/README.md) · [Next lesson](../12_Missing_And_Sparse_Values/README.md)
