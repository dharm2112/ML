# 15 · Sampling And Parallelization

**Goal** — Separate sampling from parallel execution.

With bagging_fraction=0.8 and bagging_freq=2, a sampled subset is reused across two iterations before refreshing. A zero frequency disables ordinary bagging. feature_fraction samples columns per tree. GOSS uses gradient magnitude and compensation instead of uniform row sampling.

A feature-parallel learner divides candidate features among workers and compares winners. Data-parallel workers hold row partitions and combine histograms. Voting parallelism limits communication by narrowing proposals. Threads speed local histogram work, but later boosting rounds still depend on earlier predictions.

## Check the calculation

```python
print(int(1000*.8), int(20*.5))
```

Nominal budgets of 800 rows and 10 features for fraction 0.5 on columns.

[Explore the implementation](../../examples/advanced.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Why can many workers slow a small training job?

[Module guide](../../README.md) · [Previous lesson](../14_Regularization/README.md) · [Next lesson](../16_Regression/README.md)
