# 15 · Classic scikit-learn estimators

Start with [classic.py](../../sklearn/classic.py). Fit the regressor on numerical targets or classifier on class labels. The constructor stores configuration. Fitted attributes appear after `fit`.

| Interface | What to inspect |
|---|---|
| `predict` and `staged_predict` | Final outputs or outputs after successive stages |
| `decision_function` | Classification raw scores before the link |
| `predict_proba` and `staged_predict_proba` | Classifier probability columns in `classes_` order |
| `estimators_` | Matrix of fitted regression trees, stages by trees per stage |
| `feature_importances_` | Aggregated impurity reductions, potentially biased toward many split opportunities |
| `train_score_` | Training loss at each stage, restricted to in-bag rows under sampling |
| `oob_improvement_` | Changes in out-of-bag loss when `subsample < 1` |
| `n_estimators_` | Actual stage count, possibly below the configured maximum |

The Iris fit increases `n_estimators` from 5 to 15 with `warm_start=True`. It preserves earlier trees when refitting on the same data with compatible settings. This differs from online training on new batches. In the run, `estimators_.shape` was (15,3). Binary fits and regression use one tree per stage.

For internal early stopping set `n_iter_no_change`, `validation_fraction` and `tol`. The validation rows reduce the number available to fit trees. Out-of-bag membership changes by stage, so a negative OOB improvement is a noisy diagnostic.

Use [a pipeline](../../production/churn/pipeline.py) before search. Address parameters with names like `gb__max_depth`. Save preprocessing and estimation together using [joblib](../../production/churn/train.py).

## Practice

Inspect `estimators_[0,0].tree_.node_count` and compare it with the count of leaves. Fit with subsample=1 and check hasattr before reading OOB attributes.

[Module guide](../../README.md) · [Next lesson](../16_Histogram_Gradient_Boosting/README.md)
