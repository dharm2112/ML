# 18 · Multiclass Classification

**Goal** — Compare softmax with one-versus-rest.

For K scores subtract their maximum before exponentiating. Dividing each exponential by their sum gives a distribution without changing the winning class. Cross-entropy gives gradients p−one_hot(y). A three-class multiclass round usually adds three trees.

One-versus-rest trains separate binary objectives. Their sigmoid outputs need not sum to one. Compare top classes using argmax. On the same 38 Iris rows the softmax model got 35 right and the one-versus-rest model got 34. One row is weak evidence of superiority.

## Check the calculation

```python
from math import exp
v = [exp(z-2) for z in [2,1,0]]
print([round(z/sum(v),3) for z in v])
```

[0.665, 0.245, 0.09] with class zero on top.

[Explore the implementation](../../sklearn/projects.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Why does subtracting a constant preserve the probabilities?

[Module guide](../../README.md) · [Previous lesson](../17_Binary_Classification/README.md) · [Next lesson](../19_Ranking_And_Custom_Objectives/README.md)
