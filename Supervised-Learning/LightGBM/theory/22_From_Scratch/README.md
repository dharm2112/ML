# 22 · From Scratch

**Goal** — Read a complete NumPy booster.

Run python from-scratch/histogram.py. The class learns quantile boundaries once, starts from the target mean and computes g=prediction−target and h=1. Each leaf caches a promising split. A dictionary stores nodes with children 2i and 2i+1. The maximum-gain leaf expands until the budget or candidate set is exhausted.

On the four-row dataset the first trace entry (1,0,1,12) denotes root node 1, feature 0, last left bin 1 and gain 12. L2 shrinkage gives corrections ±2 and rate 0.5 halves them. The remaining splits have insufficient gain.

This educational dense regressor excludes native categorical handling, sparse storage, missing directions and parallel execution. The official library uses optimized structures.

## Check the calculation

```python
print([6+.5*w for w in [-2,-2,2,2]])
```

[5,5,7,7]. Compare with the unregularized result in lesson 2.

[Explore the implementation](../../from-scratch/histogram.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Why must predict reuse the training cuts?

[Module guide](../../README.md) · [Previous lesson](../21_Hyperparameters/README.md) · [Next lesson](../23_Python_API/README.md)
