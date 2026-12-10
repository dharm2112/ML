import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES
from src.data_loader import load_split, validate_input
from src.predict import predict
from src.preprocessing import build_pipeline
from src.train import train_model


def test_roundtrip_and_holdout(tmp_path):
    path = tmp_path / "model.joblib"
    bundle = train_model(path)
    X_train, X_test, _, y_test = load_split()
    before = bundle["pipeline"].predict(X_test)
    after, elapsed = predict(X_test, path)
    np.testing.assert_array_equal(before, after)
    assert (after == y_test).mean() > 0.85
    assert elapsed >= 0
    assert joblib.load(path)["feature_columns"] == FEATURES
    np.testing.assert_allclose(bundle["pipeline"]["scaler"].mean_, X_train.mean())
    np.testing.assert_array_equal(predict(X_test[FEATURES[::-1]], path)[0], before)


def test_schema():
    frame = pd.DataFrame([[1., 2., 3., 4.]], columns=FEATURES)
    for bad in [frame.drop(columns=FEATURES[0]), frame.assign(extra=0), frame.astype(str), frame * np.inf, frame * np.nan, frame.iloc[:0], frame.rename(columns={FEATURES[1]: FEATURES[0]})]:
        with pytest.raises(ValueError):
            validate_input(bad)
    frame.iloc[0, 0] = np.nan
    assert validate_input(frame).isna().sum().sum() == 1


def test_missing_and_regression():
    X = pd.DataFrame([[1., 2.], [2., np.nan], [3., 4.], [4., 5.]])
    model = build_pipeline("regression", n_neighbors=2).fit(X, [10, 20, 30, 40])
    assert np.isfinite(model.predict(X)).all()
