# 14 · Regularization

**Goal** — Diagnose high variance.

Large trees can isolate a few rows with extreme gradients. Control structure with num_leaves, max_depth, min_data_in_leaf and min_gain_to_split. Shrink scores through lambda_l2 and use lambda_l1 to zero small gradient sums. LightGBM’s minimum data check uses a Hessian-based approximation.

At G=6 and H=2, an unpenalized leaf has weight −3. L2 of 1 changes it to −2. Adding L1 of 3 gives −1. Compare training and validation curves before deciding whether to shrink more. If both scores are poor, the restrictions may be excessive.

## Check the calculation

```python
print(-6/2, -6/3, -(6-3)/3)
```

−3, −2 and −1.

[Explore the implementation](../../from-scratch/histogram.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Would more regularization help if training loss has barely moved?

[Module guide](../../README.md) · [Previous lesson](../13_Feature_Handling/README.md) · [Next lesson](../15_Sampling_And_Parallelization/README.md)
