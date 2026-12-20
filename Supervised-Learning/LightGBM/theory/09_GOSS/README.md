# 9 · GOSS

**Goal** — Derive GOSS compensation.

Gradient-based One-Side Sampling keeps the largest absolute gradients and samples the remainder. If a fraction a of all rows is retained as large and b of all rows is drawn from the rest, each small row has inclusion probability b/(1−a). Multiply its gradient and Hessian by the inverse probability to restore expected sums.

With ten rows keep two large gradients and draw two of the other eight. Each sampled small row represents four rows. The retained rows have factor one. The ratio used in gain is nonlinear, so unbiased sums do not guarantee identical splits. LightGBM exposes data_sample_strategy="goss" and may begin with full-data rounds.

## Check the calculation

```python
print((1-.2)/.2, 2 + 2*4)
```

Factor 4 and total represented mass 10.

[Explore the implementation](../../examples/internals.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Why might the estimate be unstable for a very small leaf?

[Module guide](../../README.md) · [Previous lesson](../08_Histogram_Algorithm/README.md) · [Next lesson](../10_EFB/README.md)
