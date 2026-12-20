# 24 · Advanced Training

**Goal** — Compare random and adaptive search.

A ColumnTransformer passes numeric fields through and one-hot encodes contracts inside each training fold. The Pipeline keeps fitted categories local to the fold. Both searches use the same shuffled stratified folds and a fixed seed. The native deployment example uses a separate categorical approach.

RandomizedSearchCV samples five combinations. Optuna starts with two random trials and then uses past observations to propose candidates. The saved mean validation AUCs were 0.773 and 0.785 respectively. Trial budgets are small. Reserve the holdout for final assessment.

For fold-specific early stopping create an inner validation subset of each training fold and apply its fitted preprocessing to that subset. Passing the outer test data to every fit leaks information.

## Check the calculation

```python
print(5*3 + 1, 5*3)
```

16 fits for random search including refit and 15 for Optuna without refit.

[Explore the implementation](../../sklearn/tune.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Why might a fixed seed still give different timings across machines?

[Module guide](../../README.md) · [Previous lesson](../23_Python_API/README.md) · [Next lesson](../25_Evaluation_And_Explainability/README.md)
