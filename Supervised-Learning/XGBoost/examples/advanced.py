"""Custom derivatives, constrained trees, multiple targets and censoring."""
import numpy as np
import xgboost as xgb


def logistic(z, data):
    p = np.exp(-np.logaddexp(0., -z))
    return p - data.get_label(), np.maximum(p*(1-p), 1e-6)


def missed_fraction(z, data):
    # With a custom objective XGBoost passes margins, so zero represents 50%.
    positive = data.get_label() == 1
    return "missed", float(((z < 0) & positive).sum() / max(1, positive.sum()))


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    X = rng.normal(size=(500, 3))
    y = X[:, 0] + X[:, 1]*.2 + rng.normal(size=500)*.25
    train, valid = X[:400], X[400:]
    dtrain = xgb.DMatrix(train, label=y[:400] > 1, nthread=2)
    dvalid = xgb.DMatrix(valid, label=y[400:] > 1, nthread=2)
    params = dict(tree_method="hist", nthread=2, max_depth=3, seed=42)
    xgb.train(dict(params, base_score=0., disable_default_eval_metric=True), dtrain, 15,
              obj=logistic, custom_metric=missed_fraction, evals=[(dvalid, "valid")], verbose_eval=7)
    constrained = xgb.XGBRegressor(monotone_constraints=(1, 0, 0),
                                    interaction_constraints="[[0, 1], [2]]", n_jobs=2).fit(train, y[:400])
    grid = np.zeros((100, 3))
    grid[:, 0] = np.linspace(-3, 3, 100)
    assert np.all(np.diff(constrained.predict(grid)) >= -1e-7)
    targets = np.column_stack([y, X[:, 2]])
    for cls, target in [(xgb.XGBRegressor, targets), (xgb.XGBClassifier, (targets > 0).astype(int))]:
        m = cls(n_jobs=2, n_estimators=10, multi_strategy="one_output_per_tree")
        print(cls.__name__, m.fit(train, target[:400]).predict(valid[:2]))
    # Exact event times and administrative right censoring at time 3.
    event = np.exp(1 + .3*y[:400])
    surv = xgb.DMatrix(train, nthread=2)
    surv.set_float_info("label_lower_bound", np.minimum(event, 3))
    surv.set_float_info("label_upper_bound", np.where(event > 3, np.inf, event))
    aft = xgb.train(dict(params, objective="survival:aft", eval_metric="aft-nloglik"), surv, 20)
    print("AFT time predictions", aft.predict(dvalid)[:3])
