# 22 · Native DMatrix and Booster

Run `python sklearn/apis.py`. [The script](../../sklearn/apis.py) fits both APIs on the same diabetes regression split with matching histogram settings. This is a statistical exercise with a bundled dataset.

A DMatrix carries features, optional labels, weights, missing markers, names and types. Training weights are all one here. Giving a row weight two doubles its gradient and curvature contribution. QuantileDMatrix builds compressed training data. Construct validation with ref=qtrain so its bins agree with training.

Pass a parameter dictionary to `xgb.train` and supply named evaluation matrices, an evaluation-history dictionary and a fresh EarlyStopping callback. The result is a Booster. Wrapper n_estimators corresponds to native num_boost_round. Native custom objectives take raw predictions and a matrix. See [the advanced example](../../examples/advanced.py).

## Save precisely the model you evaluated

The demo selected iteration 21 with validation RMSE 53.07. The wrapper automatically uses the selected range. An ordinary native training call can retain patience rounds. `booster[:22]` and `booster.predict(valid, iteration_range=(0,22))` select the same first 22 rounds. The script compares them numerically.

Save a UBJSON checkpoint, reload into a Booster and compare predictions. Pass the checkpoint through `xgb_model` with num_boost_round=3 to add three more rounds, for a total of 25. Reapply training parameters and callbacks. The example uses a temporary directory. Store durable checkpoints separately for real runs.

For deployment use predict with output_margin for raw scores, pred_leaf for routes or pred_contribs for TreeSHAP. Preserve the original feature schema and version. Read [model IO](https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html) before deploying across environments.

## Practice

Use a model sliced to five rounds and compare its validation RMSE with 22 rounds. Verify that a reload leaves the five-round results unchanged.

[Course guide](../../README.md) · [Next lesson](../23_Projects/README.md)
