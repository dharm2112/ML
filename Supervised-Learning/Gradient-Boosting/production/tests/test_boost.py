import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from boost import Boost
from losses import regression, binary, multiclass

X = np.arange(4)[:, None]


def test_hand_calculation():
    model = Boost(stages=2, depth=1, rate=.5).fit(X, [2, 4, 8, 10])
    first, second = model.staged_scores(X)
    np.testing.assert_allclose(first, [4.5, 4.5, 7.5, 7.5])
    np.testing.assert_allclose(second, [3.75, 3.75, 8.25, 8.25])


def test_newton_step():
    m = Boost("log", stages=1, depth=1, rate=.5).fit(X, [0, 0, 1, 1])
    np.testing.assert_allclose(m.decision_function(X), [-1, -1, 1, 1])
    np.testing.assert_allclose(m.predict_proba(X).sum(axis=1), 1)


@pytest.mark.parametrize("loss", ["squared", "log"])
def test_library_parity(loss):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(150, 1))
    y = x[:, 0] + rng.normal(size=len(x))
    if loss == "log":
        y = (y > 0).astype(int)
    cls = GradientBoostingClassifier if loss == "log" else GradientBoostingRegressor
    ref = cls(n_estimators=5, max_depth=1, random_state=42).fit(x, y)
    mine = Boost(loss, stages=5, depth=1).fit(x, y)
    if loss == "log":
        np.testing.assert_allclose(mine.predict_proba(x), ref.predict_proba(x))
    else:
        np.testing.assert_allclose(mine.predict(x), ref.predict(x))


@pytest.mark.parametrize("loss", ["squared", "absolute", "quantile"])
def test_constant_and_refit(loss):
    m = Boost(loss, stages=2).fit(X, np.ones(4))
    np.testing.assert_allclose(m.predict(X), 1)
    m.fit(X, np.zeros(4))
    assert len(m.trees_) == 2
    np.testing.assert_allclose(m.predict(X), 0)


@pytest.mark.parametrize("kwargs", [dict(loss="other"), dict(rate=0), dict(stages=0),
                                    dict(depth=-1), dict(quantile=1)])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        Boost(**kwargs)


def test_invalid_data():
    with pytest.raises(RuntimeError):
        Boost().predict(X)
    with pytest.raises(ValueError):
        Boost("log").fit(X, [0]*4)
    with pytest.raises(ValueError):
        Boost().fit(X, [1, 2])
    with pytest.raises(ValueError):
        Boost().fit([[np.nan]], [1])
    with pytest.raises(ValueError):
        Boost(stages=1).fit(X, X.ravel()).predict([[1, 2]])


@pytest.mark.parametrize("fn", [lambda z: regression(2 - z), lambda z: binary(1, z)])
def test_gradients(fn):
    eps = 1e-6
    # Keep central differences away from the Huber curvature transition.
    z = np.array([-.2, .3, 1.5, 3.2])
    for key, (_, direction) in fn(z).items():
        numerical = (fn(z - eps)[key][0] - fn(z + eps)[key][0]) / (2 * eps)
        np.testing.assert_allclose(direction, numerical, atol=1e-7)


def test_huber_join():
    loss, step = regression(np.array([-1., 1.]))["Huber"]
    np.testing.assert_allclose(loss, [.5, .5])
    np.testing.assert_allclose(step, [-1., 1.])


def test_softmax():
    loss, direction = multiclass(np.eye(3), np.full((3, 3), 10000.))
    np.testing.assert_allclose(loss, np.log(3))
    np.testing.assert_allclose(direction.sum(axis=1), 0, atol=1e-12)
