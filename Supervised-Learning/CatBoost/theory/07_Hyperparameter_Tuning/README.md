# 7 · Hyperparameter Tuning

**Goal** — Select tree count and compare three searches.

Run `python sklearn/tune.py`. Split the 300 training rows into three stratified folds with seed 42. Each estimator gets the categorical column at fit time so scikit-learn can clone its parameters. The test file stays closed.

| Parameter | What to try and why |
|---|---|
| iterations, learning_rate | Allow more rounds for smaller updates. Select the budget with validation. |
| depth | Try 3 and 5. Symmetric leaf capacity increases from 8 to 32. |
| loss_function, eval_metric | Optimize Logloss and decide whether selection should favor loss or AUC. |
| l2_leaf_reg | Compare 1 and 5 to shrink noisy leaves. |
| random_strength | Vary the noise added to candidate scores to diversify split choices. |
| border_count | Compare 32 and 128 numeric borders for speed and fidelity. |
| boosting_type | Compare Ordered and Plain under the same split. |
| bootstrap_type | Bayesian assigns random weights. Bernoulli samples rows using subsample. |
| early_stopping_rounds | Give validation time to improve. The churn pilot uses patience 20. |
| task_type | Start on CPU. Benchmark GPU on supported hardware. |

The [search report](../../outputs/search.json) gives mean fold ROC-AUC 0.8015 for both the full grid and five random combinations. Five Optuna trials reached 0.7960. Search budgets differ. Small searches can revisit choices.

The separate deployment example uses a fixed Ordered configuration and early stopping. Its best iteration index was 52. Refit with 53 trees on all training rows. A validation set reused to select settings cannot also serve as the final test.

## Check the calculation

```python
print(2*2*2*3, 5*3, 52+1)
```

The grid uses 24 fits, each smaller search uses 15, and the pilot selects 53 trees.

[Explore the implementation](../../sklearn/tune.py)

## Practice

How would you nest early stopping inside each fold without sharing validation rows across folds?

[Module guide](../../README.md) · [Previous lesson](../06_Regression/README.md) · [Next lesson](../08_Evaluation/README.md)
