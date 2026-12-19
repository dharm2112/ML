import numpy as np
import pytest

from boost import Boost
from loan import classifier, data, load, predict, train
from projects import housing

X = np.arange(1, 6)[:, None]
Y = [-1, -1, 1, -1, 1]


def test_trace():
    model = Boost().fit(X, Y)
    np.testing.assert_allclose(model.weights[1], [.125, .125, .125, .5, .125])
    np.testing.assert_allclose(np.sum(model.weights, axis=1), 1)
    np.testing.assert_allclose(model.steps[0][2], np.log(2))
    np.testing.assert_array_equal(model.predict(X), Y)


def test_perfect():
    model = Boost().fit(X, [-1, -1, 1, 1, 1])
    assert len(model.steps) == 1
    assert np.isfinite(model.decision_function(X)).all()


def test_chance():
    with pytest.raises(ValueError, match="chance"):
        Boost().fit([[1], [1]], [-1, 1])


def test_samme_scale():
    scratch = Boost(1).fit(X, Y)
    other = classifier(rounds=1).fit(X, Y)
    assert other.estimator_weights_[0] == pytest.approx(2 * scratch.steps[0][2])
    np.testing.assert_array_equal(other.predict(X), scratch.predict(X))


def test_stages():
    train_x, test_x, y, _ = data()
    model = classifier().fit(train_x, y)
    np.testing.assert_array_equal(list(model.staged_predict(test_x))[-1], model.predict(test_x))


def test_regression():
    for result in housing().values():
        assert result["rmse"] >= result["mae"] >= 0


@pytest.mark.parametrize("rows", [[], [{}], [None]] + [
    [{"income": i, "debt": 0, "history_years": 1}]
    for i in (0, -1, True, "5", np.nan, np.inf)])
def test_invalid(rows):
    with pytest.raises(ValueError):
        predict({}, rows)


def test_reload(tmp_path):
    path = tmp_path / "test.joblib"
    metrics = train(path)
    assert 0 <= metrics["roc_auc"] <= 1
    assert sum(map(sum, metrics["confusion"])) == 150
    bundle = load(path)
    row = {"debt": 1200, "income": 4800, "history_years": 4}
    expected = bundle["model"].predict([[4800, 1200, 4]]).tolist()
    assert predict(load(path), [row]) == expected
