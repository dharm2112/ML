# 13 · Feature Handling

**Goal** — Prepare features without leakage.

Fit numeric bin boundaries using training data. Reuse the mapping through a reference Dataset. Moving from 255 to 31 bins reduces candidate counts per feature from at most 254 to 30. This can reduce histogram work while discarding useful distinctions.

For a categorical contract, keep a fixed vocabulary and declare an unordered pandas categorical. Native Dataset construction is lazy. After construction raw data can be freed to reduce memory. Retain raw data if a later training step needs it. Rebuild the Dataset when changing construction options such as max_bin.

## Check the calculation

```python
print(255-1, 31-1)
```

254 and 30 interior boundaries.

[Explore the implementation](../../production/churn.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Why is a validation-only contract category a schema concern?

[Module guide](../../README.md) · [Previous lesson](../12_Missing_And_Sparse_Values/README.md) · [Next lesson](../14_Regularization/README.md)
