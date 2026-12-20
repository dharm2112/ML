# 4 · Tree Growth Strategies

**Goal** — Choose which leaf to expand.

Depth-wise or level-wise growth processes a frontier before moving down a level. Leaf-wise or best-first growth compares feasible gains across the frontier. It can revisit the same branch many times.

Suppose two leaves offer gains 9 and 4. Expanding the first produces candidates worth 8 and 1. A level-wise strategy finishing that level takes 4 next. Best-first takes 8. Over two expansions this gives a local improvement of 17 versus 13. This greedy choice provides no guarantee about future gains.

## Check the calculation

```python
print(9 + max(4, 8, 1), 9 + 4)
```

17 and 13 for the same number of splits.

[Explore the implementation](../../from-scratch/histogram.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

What changes if the leaf worth 8 is already at maximum depth?

[Module guide](../../README.md) · [Previous lesson](../03_Architecture/README.md) · [Next lesson](../05_Mathematical_Foundations/README.md)
