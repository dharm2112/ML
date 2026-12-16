import numpy as np
import pytest
import xgboost as xgb
from newton import NewtonTrees, derivatives, softmax_stats

X = np.arange(4.)[:, None]
Y = np.array([2., 4., 8., 10.])


def test_three_cuts():
    tree = NewtonTrees(rounds=1, depth=1, eta=.5)
    g, h = derivatives(Y, np.full(4, 6.))
    np.testing.assert_allclose([s[0] for s in tree.candidates(X, g, h)], [6, 12, 6])
    np.testing.assert_allclose(tree.fit(X, Y).predict(X), [5, 5, 7, 7])


@pytest.mark.parametrize("option", [dict(gamma=12), dict(min_child_weight=3), dict(alpha=6),
                                   dict(depth=0)])
def test_reject(option):
    m = NewtonTrees(rounds=1, **option).fit(X, Y)
    assert m.trees[0].column == -1
    np.testing.assert_allclose(m.predict(X), 6)


@pytest.mark.parametrize("binary", [False, True])
def test_parity(binary):
    y = np.array([0, 0, 1, 1]) if binary else Y
    m = NewtonTrees(binary=binary, rounds=3, depth=1, eta=.3, min_child_weight=.1).fit(X, y)
    cls = xgb.XGBClassifier if binary else xgb.XGBRegressor
    ref = cls(n_estimators=3, max_depth=1, learning_rate=.3, min_child_weight=.1,
              base_score=float(y.mean()), tree_method="exact", n_jobs=2).fit(X, y)
    np.testing.assert_allclose(m.margin(X), ref.predict(X, output_margin=True), atol=1e-6)
    assert m.loss[-1] < m.loss[0]


def test_missing_and_zero():
    A = np.array([[np.nan], [0], [0], [np.nan]])
    m = NewtonTrees(rounds=1).fit(A, [1, 0, 0, 1])
    assert m.trees[0].missing_left
    assert m.predict(A)[0] > m.predict(A)[1]


@pytest.mark.parametrize("opts", [dict(rounds=0), dict(eta=2), dict(alpha=-1),
                                  dict(l2=np.inf), dict(depth=-1), dict(gamma=-2)])
def test_options(opts):
    with pytest.raises(ValueError):
        NewtonTrees(**opts)


def test_inputs():
    with pytest.raises(RuntimeError):
        NewtonTrees().predict(X)
    with pytest.raises(ValueError):
        NewtonTrees(binary=True).fit(X, [0]*4)
    with pytest.raises(ValueError):
        NewtonTrees().fit(X, [0, 1])
    with pytest.raises(ValueError):
        NewtonTrees().fit(X, Y).predict([[1, 2]])
    with pytest.raises(ValueError):
        NewtonTrees().fit([[np.inf]], [1])


def test_derivatives():
    y = np.array([0., 1.])
    z = np.array([-.2, .9])
    eps = 1e-4
    def loss(v):
        return np.logaddexp(0., v) - y*v
    g, h = derivatives(y, z, True)
    np.testing.assert_allclose(g, (loss(z+eps)-loss(z-eps))/(2*eps), atol=1e-7)
    np.testing.assert_allclose(h, (loss(z+eps)+loss(z-eps)-2*loss(z))/eps**2, atol=1e-6)
    G, H = softmax_stats([1], np.full((1, 3), 10000.))
    np.testing.assert_allclose(G, [[1/3, -2/3, 1/3]])
    np.testing.assert_allclose(H.sum(axis=2), 0, atol=1e-12)
