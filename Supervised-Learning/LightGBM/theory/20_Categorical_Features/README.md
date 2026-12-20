# 20 · Categorical Features

**Goal** — Route contract categories consistently.

Native categorical splits can separate a set of categories from its complement. With three plans the useful partition might be monthly versus both longer plans. For small vocabularies one-vs-rest splits may suffice. For larger ones LightGBM can sort categories by gradient and Hessian statistics before searching grouped cuts.

Use stable nonnegative integer codes marked categorical or unordered pandas categories. Negative codes represent missing values. Arbitrary numeric thresholds on plan IDs imply an artificial order. For high cardinality try cat_smooth, min_data_per_group and validation on unseen groups. The service accepts explicit nulls and rejects unknown plan names to surface schema changes.

## Check the calculation

```python
import pandas as pd
print(pd.Categorical(["monthly","new",None], categories=["monthly","annual","two_year"]).codes)
```

[0, −1, −1]. Without validation the new plan collapses into missing.

[Explore the implementation](../../production/churn.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

How would you introduce a fourth plan without changing existing codes?

[Module guide](../../README.md) · [Previous lesson](../19_Ranking_And_Custom_Objectives/README.md) · [Next lesson](../21_Hyperparameters/README.md)
