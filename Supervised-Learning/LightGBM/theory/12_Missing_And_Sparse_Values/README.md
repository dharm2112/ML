# 12 · Missing And Sparse Values

**Goal** — Distinguish nulls and real zeros.

A support-call count of zero is observed information. A missing count means the source did not supply it. By default LightGBM handles NaN and treats implicit sparse entries as zeros. Setting zero_as_missing=true changes the meaning of both explicit and implicit zeros.

For observed values [0,2] and one missing row, compare sending the missing row left or right at a cut of 1. If gradients are [2,−2,2] with unit curvature, assigning it left produces sums 4 and −2. Sending it right produces 2 and 0. Use the gain formula before choosing the default branch.

## Check the calculation

```python
print(.5*(16/3 + 4/2 - 4/4), .5*(4/2 - 4/4))
```

Gains about 3.17 and 0.5 with λ=1.

[Explore the implementation](../../production/churn.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

When would zero_as_missing corrupt an indicator matrix?

[Module guide](../../README.md) · [Previous lesson](../11_Leafwise_Tree_Construction/README.md) · [Next lesson](../13_Feature_Handling/README.md)
