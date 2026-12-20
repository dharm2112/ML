# 23 · Python API

**Goal** — Use both Python interfaces.

After [installation](../../README.md#quick-start), run python sklearn/projects.py for the estimator interface. Use fit and predict for LGBMRegressor. LGBMClassifier.predict_proba returns columns corresponding to classes_. Verify the positive class before selecting its column.

Run python production/churn.py for the native interface. lgb.train receives Dataset objects and returns a Booster. record_evaluation stores round history. early_stopping waits 15 rounds for validation improvement. Use the best iteration count to refit on all 300 training rows. The pilot selected round 60. The saved tree file reloads with lgb.Booster(model_file=...). Feature importance can count splits or accumulate gain.

## Check the calculation

```python
import lightgbm as lgb
print(lgb.__version__, lgb.LGBMClassifier(n_estimators=60).n_estimators)
```

The tested release prints 4.7.0 and a 60-round budget.

[Explore the implementation](../../production/churn.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Why can best_iteration differ from the length of the validation history?

[Module guide](../../README.md) · [Previous lesson](../22_From_Scratch/README.md) · [Next lesson](../24_Advanced_Training/README.md)
