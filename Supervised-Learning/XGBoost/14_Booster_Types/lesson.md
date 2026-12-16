# 14 · Boosters and dropout

A booster specifies the model added or updated at each step. **gbtree** accumulates regression trees. **gblinear** updates coefficients of a linear predictor, so standardizing inputs and considering its own penalties matters. **DART** temporarily omits some existing trees when computing the next update and adjusts weights to accommodate the new tree.

[The Wine experiment](../15_Sampling_and_Feature_Selection/experiments.py) compares 50 rounds, standardizing from the training split. Validation log losses were .162 for trees, .161 with dropout and .040 for the linear booster. Use [the report](../outputs/experiments.json) to compare accuracy and time. The first fit includes startup effects. These small validation results are illustrative.

| Dropout option | Effect |
|---|---|
| rate_drop | Probability scale for dropping existing trees. At .15 and 20 trees, uniform sampling without special rules drops three on average |
| skip_drop | Probability of bypassing dropout for a round. At .1 roughly one round in ten skips it |
| one_drop | Require at least one drop on an active round when trees are available |
| sample_type | uniform gives equal sampling chances, weighted depends on existing tree weights |
| normalize_type | tree and forest use different rescaling rules for dropped contributions and the new tree |

The installed 3.4.1 build warns about `booster="dart"`. Use gbtree with dropout parameters, as in the lab. The roadmap’s uniform_drop and weight_drop refer to sampling choices. Pass `sample_type="uniform"` or `"weighted"`. The [parameter guide](https://xgboost.readthedocs.io/en/stable/parameter.html) marks gblinear deprecated. It remains here for comparison. See [DART training](https://xgboost.readthedocs.io/en/stable/tutorials/dart.html).

## Practice

Set skip_drop to 1 and compare the predictions with standard gbtree. Time repeated warm fits before making a speed claim.

[Course guide](../README.md) · [Next lesson](../15_Sampling_and_Feature_Selection/lesson.md)
