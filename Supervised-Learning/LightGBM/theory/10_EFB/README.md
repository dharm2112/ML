# 10 · EFB

**Goal** — Bundle sparse features safely.

Exclusive Feature Bundling assigns disjoint bin offsets to sparse columns that rarely activate together. For two strictly exclusive indicators use 0 for neither, 1 for A and 2 for B. A row with both active would violate this code.

Treat each feature as a graph vertex and co-occurrence as a conflict edge. A greedy pass tries an existing compatible bundle before creating a new one. Checking nonzero row intersections detects collisions. Dense columns offer little opportunity. The demonstration rejects every collision and only encodes binary features.

## Check the calculation

```python
print([a+2*b for a,b in [(1,0),(0,1),(0,0)]])
```

[1, 2, 0]. Separate offsets preserve feature identity.

[Explore the implementation](../../examples/internals.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Why would simply adding the two indicator columns lose information?

[Module guide](../../README.md) · [Previous lesson](../09_GOSS/README.md) · [Next lesson](../11_Leafwise_Tree_Construction/README.md)
