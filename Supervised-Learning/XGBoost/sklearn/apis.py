"""Match wrapper and native training, then save, slice and continue a checkpoint."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import xgboost as xgb
from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.multiclass import OneVsRestClassifier


def compare(folder):
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    a, b, c, d = train_test_split(X, y, random_state=42)
    params = dict(objective="reg:squarederror", max_depth=3, learning_rate=.1, seed=42,
                  eval_metric="rmse", tree_method="hist", nthread=2)
    model = xgb.XGBRegressor(**params, n_estimators=180).set_params(early_stopping_rounds=10)
    model.fit(a, c, eval_set=[(a, c), (b, d)], verbose=False)
    rounds = model.best_iteration + 1
    print(model.get_params()["max_depth"], rounds, model.best_score, model.evals_result().keys())
    print("Leaves", model.apply(b.iloc[:1]).shape, "importance", model.feature_importances_)
    print("First tree", model.get_booster().get_dump()[0])
    train = xgb.DMatrix(a, label=c, weight=np.ones(len(c)), missing=np.nan, nthread=2)
    valid = xgb.DMatrix(b, label=d, nthread=2)
    print(train.feature_names, train.feature_types)
    history = {}
    booster = xgb.train(params, train, 180, evals=[(train, "train"), (valid, "valid")],
                        evals_result=history, verbose_eval=False,
                        callbacks=[xgb.callback.EarlyStopping(rounds=10)])
    best = booster[:booster.best_iteration + 1]
    expected = model.predict(b)
    np.testing.assert_allclose(expected, best.predict(valid), rtol=1e-5)
    np.testing.assert_allclose(expected, booster.predict(valid, iteration_range=(0, rounds)), rtol=1e-5)
    checkpoint = folder / "best.ubj"
    best.save_model(checkpoint)
    restored = xgb.Booster()
    restored.load_model(checkpoint)
    np.testing.assert_allclose(expected, restored.predict(valid))
    continued = xgb.train(params, train, 3, xgb_model=checkpoint)
    assert continued.num_boosted_rounds() == rounds + 3
    qtrain = xgb.QuantileDMatrix(a, label=c, nthread=2)
    qvalid = xgb.QuantileDMatrix(b, label=d, ref=qtrain, nthread=2)
    print("QuantileDMatrix", xgb.train(params, qtrain, 5).predict(qvalid)[:2])
    for obj in ["reg:squarederror", "reg:absoluteerror", "reg:pseudohubererror",
                "reg:squaredlogerror", "reg:quantileerror"]:
        opts = {"quantile_alpha": .9} if obj == "reg:quantileerror" else {}
        # A central starting value avoids tiny initial pseudo-Huber curvature.
        m = xgb.XGBRegressor(objective=obj, n_estimators=30, n_jobs=2, base_score=float(c.median()),
                             max_delta_step=10, **opts)
        print(obj, "MAE", mean_absolute_error(d, m.fit(a, c).predict(b)))
    return rounds


def classify():
    X, y = load_iris(return_X_y=True)
    a, b, c, d = train_test_split(X, y, random_state=42, stratify=y)
    for m in [xgb.XGBClassifier(n_jobs=2, objective="multi:softprob"),
              OneVsRestClassifier(xgb.XGBClassifier(n_jobs=2))]:
        m.fit(a, c)
        print(type(m).__name__, m.predict_proba(b[:2]), d[:2], m.score(b, d))
    labels = (c == 2).astype(int)
    binary = xgb.XGBClassifier(n_jobs=2).fit(a, labels, sample_weight=np.where(labels, 2., 1.))
    print("Binary", binary.predict_proba(b[:2]), d[:2] == 2)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        compare(Path(directory))
    classify()
