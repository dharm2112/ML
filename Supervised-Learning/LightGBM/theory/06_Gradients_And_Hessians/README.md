# 6 · Gradients And Hessians

**Goal** — Differentiate three losses.

Differentiating (F−y)²/2 gives g=F−y and h=1. With F=6 and y=2 these are 4 and 1.

For binary cross-entropy write ℓ=log(1+exp(F))−yF. Differentiation gives g=p−y and h=p(1−p), where p is the sigmoid. At p=0.8 and y=1 the gradient is negative, so the score should rise.

Multiclass cross-entropy is log Σ exp(Fₖ) minus the true score. Its gradient is pₖ−I(y=k). For probabilities [0.2,0.5,0.3] and class 1 indexed from zero, the vector is [0.2,−0.5,0.3]. The full Hessian is diag(p)−ppᵀ. Tree implementations can approximate curvature per class.

## Check the calculation

```python
p = .8
print(round(p-1, 2), round(p*(1-p), 2))
```

−0.2 and 0.16.

[Explore the implementation](../../examples/advanced.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Why can overconfident mistakes make an unregularized Newton step huge?

[Module guide](../../README.md) · [Previous lesson](../05_Mathematical_Foundations/README.md) · [Next lesson](../07_Leaf_Weight_And_Split_Gain/README.md)
