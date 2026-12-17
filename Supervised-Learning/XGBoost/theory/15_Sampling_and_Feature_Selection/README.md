# 15 · Sampling and feature selection

In [experiments.py](../../examples/experiments.py), each setting changes a particular source of flexibility. The baseline uses all rows. With 133 training rows and subsample .7 the expected count is roughly 93. Subsampling can reduce variance across correlated trees but may leave too few rare positives.

With uniform sampling, all rows receive equal selection probability. Gradient-based sampling uses a priority proportional to √(g²+λh²). With λ=1 and h=1, rows with gradients 0 and 3 have weights 1 and √10. The higher-gradient example receives more attention. Use hist and check compatibility with [the installed release](https://xgboost.readthedocs.io/en/stable/parameter.html).

Column sampling compounds. Beginning with 64 predictors, .5 by tree, .5 by level and .5 by node leaves about 8 candidates for a split. The tree subset persists, the level subset changes by depth, and the node subset changes by candidate split. Aggressive sampling may hide both halves of an interaction.

![Training versus validation loss, depth and sample size](../../outputs/visualizations/curves.png)

The row-sampled Wine fit had log loss .028 on training and .123 on validation. The full-data fit reached .019 and .162. Compare repeated folds before retaining a sampling rule. For explicit selection, compute importances in training folds, select a subset, refit and measure held-out performance. Sampling alone leaves all columns in the serving schema.

## Practice

Change column sampling to .5 throughout and measure the spread across five seeds. Check whether highly ranked variables remain important with correlated alternatives available.

[Course guide](../../README.md) · [Next lesson](../16_Categorical_Features/README.md)
