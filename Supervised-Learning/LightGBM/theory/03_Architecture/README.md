# 3 · Architecture

**Goal** — Follow one row through the training system.

The native Dataset learns bin mappings and stores labels. A validation Dataset can reference the training one to reuse its boundaries. Each round computes gradients and curvature, sums them in bins, searches leaf candidates and updates scores. The resulting Booster stores trees.

At inference, a numeric row follows the saved thresholds in each tree. It needs neither the training labels nor a new fit of the bins. Sum the tree outputs on the raw scale before applying a task-specific link. A raw binary score of zero corresponds to even odds.

## Check the calculation

```python
from math import exp
print(1 / (1 + exp(-0.0)))
```

0.5 with the standard binary sigmoid.

[Explore the implementation](../../production/churn.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Why should validation data reuse training cuts?

[Module guide](../../README.md) · [Previous lesson](../02_Ensemble_Learning/README.md) · [Next lesson](../04_Tree_Growth_Strategies/README.md)
