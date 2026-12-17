# 21 · Work through the sklearn interface

Use [the API experiment](../../sklearn/apis.py) for a direct comparison. XGBRegressor handles numeric targets. XGBClassifier expects consecutive class IDs beginning at zero. Use `get_params` and `set_params` to inspect constructor arguments and configure the estimator before fitting.

```python
from xgboost import XGBClassifier
model = XGBClassifier(n_estimators=200, eval_metric="logloss",
                      early_stopping_rounds=12, n_jobs=2, random_state=42)
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
print(model.best_iteration, model.best_score)
print(model.predict(X_valid[:2]), model.predict_proba(X_valid[:2]))
```

The validation data must have the same fitted representation as training data. An ordinary pipeline may leave a separately passed eval_set untransformed. Fit transformations on the training fold and explicitly transform validation features if using early stopping.

| Wrapper | What to check |
|---|---|
| evals_result() | Per-round history after providing evaluation data |
| best_iteration and best_score | Available with early stopping. Iterations start at zero |
| apply(X) | Leaf IDs for each example and tree |
| feature_importances_ | Aggregated feature scores by configured importance type |
| get_booster() | Access native get_score and get_dump |
| save_model and load_model | Reload model parameters and trees with compatible preprocessing |

For best_iteration=21 use 22 rounds. Use iteration_range=(0,22) for explicit inference. Historical best_ntree_limit examples can confuse tree and iteration counts, especially for multiclass models. Check the [Python API](https://xgboost.readthedocs.io/en/stable/python/python_api.html).

Study [GridSearchCV](../../examples/projects.py) for regression and [RandomizedSearchCV](../../production/src/train.py) for classification. Churn uses a Pipeline with native categories or a ColumnTransformer for one-hot encoding. Three stratified folds and eight candidates give 24 validation fits plus refitting.

## Practice

Compare the stage count from apply with the number of trees in the full dump after patience expires. Explain why these can differ.

[Course guide](../../README.md) · [Next lesson](../22_Native_API/README.md)
