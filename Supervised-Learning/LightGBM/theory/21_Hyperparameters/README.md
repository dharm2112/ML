# 21 · Hyperparameters

**Goal** — Plan a small search budget.

Use a task-specific objective for training and a metric aligned with model selection. Start with these illustrative ranges and inspect validation behavior before enlarging the search.

| Control | Starting choices | Interaction |
|---|---|---|
| num_leaves, max_depth | 7, 15, 31 and 3–8 | Cap leaves at 2^depth when depth is positive |
| learning_rate, n_estimators | 0.03–0.15 and 100–500 | Smaller steps often need more rounds. Native iterations can be set with num_boost_round |
| min_data_in_leaf, min_gain_to_split | 5–50 and 0–1 | Check sample size and objective scale |
| lambda_l1, lambda_l2 | 0, 0.1, 1, 10 | Shrink weak leaves |
| feature_fraction, bagging_fraction, bagging_freq | 0.7–1, 0.7–1, 1–5 | Use uniform row sampling with a positive frequency |
| max_bin | 31, 63, 255 | Rebuild Dataset for each choice |
| boosting_type | gbdt or dart | Use a fixed budget for DART |

The wrapper uses n_estimators for num_iterations. Avoid passing conflicting aliases. Common wrapper names include min_child_samples, min_split_gain, reg_alpha, reg_lambda, colsample_bytree, subsample and subsample_freq.

## Check the calculation

```python
print(3*3*3, 5*3)
```

A nine-setting grid costs 27 fits with three folds. Sampling five costs 15 before refit.

[Explore the implementation](../../sklearn/tune.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Why might a 31-leaf search be wasted with max_depth=3?

[Module guide](../../README.md) · [Previous lesson](../20_Categorical_Features/README.md) · [Next lesson](../22_From_Scratch/README.md)
