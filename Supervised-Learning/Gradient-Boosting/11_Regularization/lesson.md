# 11 · Control complexity

Boosting can eventually memorize noise. Compare training and validation scores before adding complexity. On the same synthetic Friedman regression split the [experiment](../15_Scikit_Learn/classic.py) produced the following results.

| Configuration | Stages | Training R² | Validation R² |
|---|---:|---:|---:|
| Depth 9 | 200 | 1.000 | 0.706 |
| Depth 2, larger leaves, subsampling, early stopping | 106 | 0.848 | 0.787 |

The second fit changed several controls together, so the improvement cannot be attributed to one setting.

- `min_samples_split` controls whether a node can split. `min_samples_leaf` requires support in **each** child. A node with 12 rows can pass a split minimum of 10 yet fail a leaf minimum of 7.
- `max_depth` limits path length and interactions. `max_leaf_nodes` budgets terminal regions. `ccp_alpha` penalizes unnecessary leaves after a tree grows.
- `max_features` samples candidate predictors. `subsample` samples training rows. Shrinkage reduces each correction. Early stopping limits how many corrections accumulate.

In regularized Newton boosting, a leaf weight w can receive penalties α abs(w) and λw²/2. L1 can set weak contributions to zero. L2 pulls estimates toward zero continuously. These explicit penalties belong to implementations such as XGBoost. Classic sklearn gradient boosting exposes structural controls instead.

## Practice

Make a one-variable-at-a-time comparison from the depth-nine baseline. Record the train–validation gap and fit time. Keep randomness fixed.

[Module guide](../README.md) · [Next lesson](../12_Stochastic_Gradient_Boosting/lesson.md)
