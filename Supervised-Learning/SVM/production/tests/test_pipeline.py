import joblib
import numpy as np
import pytest
from src.data_loader import load_split, validate
from src.train import train_model
from src.predict import predict
from src.evaluate import monitor
from src.utils import load_model


def test_train_reload_and_monitor(tmp_path):
    path = tmp_path / "svc.joblib"
    before = train_model(path)
    bundle = load_model(path)
    X, test, y, target = load_split()
    assert set(X.index).isdisjoint(test.index)
    np.testing.assert_allclose(list(bundle["mean"].values()), X.mean())
    np.testing.assert_allclose(predict(test, before)[1], predict(test[test.columns[::-1]], bundle)[1])
    assert monitor(test, bundle, target)["roc_auc"] > 0.9
    sample = test.head(5).copy()
    sample.iloc[0, 0] = np.nan
    assert np.isfinite(predict(sample, bundle)[1]).all()
    sample.iloc[:, 1] += 1000
    assert sample.columns[1] in monitor(sample, bundle)["review"]
    assert monitor(sample, bundle, [0] * 5)["roc_auc"] is None
    joblib.dump({"version": "old"}, path)
    with pytest.raises(ValueError):
        load_model(path)


def test_invalid_schema_and_missing_model(tmp_path):
    X = load_split()[0].head(2)
    cols = list(X.columns)
    for bad in [X.iloc[:0], X.iloc[:, 1:], X.assign(extra=1), X.astype(str), X * np.nan,
                X.rename(columns={cols[1]: cols[0]}), X.assign(**{cols[0]: np.inf})]:
        with pytest.raises(ValueError):
            validate(bad, cols)
    with pytest.raises(FileNotFoundError, match="src.train"):
        load_model(tmp_path / "missing.joblib")
