# 19 · Ranking And Custom Objectives

**Goal** — Rank documents within queries.

Group lengths describe contiguous query blocks. A group list [3,2] partitions five documents into two queries. Split by query to keep related documents together. LambdaRank weights pairwise score updates by how much a swap affects ranking quality. LambdaMART fits boosted trees to those updates.

DCG@k sums gain divided by log₂(rank+1). NDCG divides by ideal DCG. With relevance [1,2] use gains [1,3]. The ideal order reverses them. In the project twenty independent test queries each have six documents.

For custom training, an objective receives raw predictions and a Dataset and returns gradient and Hessian arrays. A custom evaluator returns name, value and whether larger is better. See [both functions](../../examples/advanced.py).

## Check the calculation

```python
from math import log2
print((1 + 3/log2(3))/(3 + 1/log2(3)))
```

About 0.797 for the reversed two-document ranking.

[Explore the implementation](../../sklearn/projects.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Why is a random document split risky?

[Module guide](../../README.md) · [Previous lesson](../18_Multiclass_Classification/README.md) · [Next lesson](../20_Categorical_Features/README.md)
