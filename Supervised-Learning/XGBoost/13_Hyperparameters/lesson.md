# 13 · Parameter guide for the Python examples

Read these as effective starting values for tree boosting in the tested 3.4.1 installation. Many wrapper arguments display None to let the engine choose. Use [the official reference](https://xgboost.readthedocs.io/en/stable/parameter.html) for release changes. Inspect `model.get_params()` before fitting and `model.get_booster().save_config()` immediately after training. A reloaded prediction artifact does not preserve every training option.

## Runtime

| Parameter | Default and domain | Decision |
|---|---|---|
| booster | gbtree, legacy dart and gblinear | Use trees for interactions. See lesson 14 for compatibility |
| device | cpu, cuda or cuda:ordinal | Benchmark end-to-end transfer and training before choosing |
| verbosity | 1, integer 0–3 | 0 silent, 1 warnings, 2 info, 3 debug |
| validate_parameters | True in Python, boolean | Keep enabled to surface unused keys |
| nthread or wrapper n_jobs | Available threads, use a positive count | Two per fit limits oversubscription during concurrent searches |

## Tree construction and sampling

| Parameter | Default and range | Effect and interaction |
|---|---|---|
| learning_rate or eta | .3, [0,1] | Lower values usually need more rounds. Zero leaves the initial prediction unchanged |
| gamma or min_split_loss | 0, ≥0 | Larger values reject weak splits, especially with shallow residual signal |
| max_depth | 6, integer ≥0 | Deeper trees learn interactions and consume memory. Zero means unlimited where supported. Exact needs a positive bound |
| min_child_weight | 1, ≥0 | Minimum sum of Hessians. Raising it suppresses tiny or saturated children |
| max_delta_step | 0, ≥0 | Zero disables clipping. Positive values constrain leaf movement on imbalanced data |
| subsample | 1, (0,1] | Lower fractions add noise and can miss rare examples |
| sampling_method | uniform or gradient_based, default uniform | Gradient-based sampling requires hist. Check device support on older versions |
| colsample_bytree | 1, (0,1] | Restrict predictors once for the tree |
| colsample_bylevel | 1, (0,1] | Further restrict the tree set by depth |
| colsample_bynode | 1, (0,1] | Further restrict each split. Unsupported with exact |
| reg_alpha | 0, ≥0 | L1 suppresses small gradient sums |
| reg_lambda | 1, ≥0 | L2 shrinks low-curvature leaves most |
| tree_method | auto, hist, approx or exact | Auto selects hist in the current engine. Compare binning with exact |
| max_bin | 256, integer ≥2 | Higher resolution can increase memory and fit time |
| grow_policy | depthwise or lossguide, default depthwise | Lossguide prioritizes best available gains. Combine with leaf limits |
| max_leaves | 0, integer ≥0 | Zero removes this leaf cap. Use hist or approx |
| max_cat_to_onehot | 4, integer ≥1 | Cardinality below this cutoff uses one-category splits |
| max_cat_threshold | 64, integer ≥1 | Limits categories considered in partition search and can curb memorization |

## Task and training controls

| Parameter | Default and domain | Use |
|---|---|---|
| objective | reg:squarederror for regression, binary:logistic for binary wrapper | Select a supported objective or compatible callable |
| base_score | Automatically estimated for supported tasks | For binary logistic use an explicit value strictly between 0 and 1 when overriding |
| eval_metric | Objective-dependent, e.g. rmse or logloss | A name, ordered list or supported callable. Last metric drives ordinary stopping |
| seed or random_state | Engine seed 0 by default | Choose an integer and record split seeds too |
| scale_pos_weight | 1, nonnegative | Try the negative/positive ratio as a starting point. Validate calibration |
| n_estimators | Wrapper 100 rounds, use positive integers | Native num_boost_round defaults to 10. Tune with eta |
| early_stopping_rounds | None or positive patience | Supply validation data. More patience tolerates noisy curves |
| eval_set | None or ordered list of (X,y) pairs in fit | Last pair drives ordinary early stopping. Keep test data separate |
| callbacks | None or list of training callbacks | Recreate per fit. Specify evaluation name and direction when needed |

## A small controlled comparison

```python
from xgboost import XGBClassifier
model = XGBClassifier(n_estimators=150, learning_rate=.08, max_depth=3,
                      subsample=.8, colsample_bytree=.75, reg_lambda=2,
                      eval_metric="logloss", early_stopping_rounds=10, n_jobs=2)
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
print(model.best_iteration + 1, model.best_score)
```

If 20 columns survive preprocessing, .75 by tree leaves 15 candidates before further sampling. A minimum child weight of 2 permits two unit-Hessian regression rows but requires at least eight unweighted logistic rows even at p=.5. [Run controlled experiments](../15_Sampling_and_Feature_Selection/experiments.py).

## Practice

Start at depth two and eta .1. Double the rounds while halving eta. Record training and validation losses, leaf count and elapsed time. Identify which settings affect structure and which affect deployment cost.

[Course guide](../README.md) · [Next lesson](../14_Booster_Types/lesson.md)
