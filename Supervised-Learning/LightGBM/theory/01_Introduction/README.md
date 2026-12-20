# 1 · Introduction

**Goal** — Explain where training time goes.

Imagine comparing every possible rent threshold for a million apartments. Two nearly identical rents may separate only one pair. Grouping rents into 64 ordered bins leaves at most 63 boundaries to score after building the histogram.

Microsoft researchers introduced LightGBM in 2017 to make gradient boosting practical on large, wide tables. Its design combines binned statistics with best-first tree growth. Optional gradient sampling reduces row work and bundling reduces sparse feature work. These choices help on tabular problems such as churn and ranking. A small noisy dataset can overfit deep branches, and coarse bins can hide a useful threshold.

Classic gradient boosting may scan individual values. XGBoost also supports histograms and best-first growth. Compare the settings before claiming one library is faster.

## Check the calculation

```python
print(64 - 1)
```

63 candidate boundaries, even if millions of rows share them.

[Explore the implementation](../../examples/benchmark.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Would 64 bins save much work on a binary indicator?

[Module guide](../../README.md) · [Next lesson](../02_Ensemble_Learning/README.md)
