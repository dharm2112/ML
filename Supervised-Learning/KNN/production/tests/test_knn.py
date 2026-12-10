"""Numerical/reference checks, not just implementation-shaped assertions."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

spec = importlib.util.spec_from_file_location("scratch_knn", Path(__file__).resolve().parents[2] / "from-scratch" / "knn.py")
scratch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scratch)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "chebyshev", "minkowski", "cosine"])
def test_sklearn_parity(weights, metric):
    rng = np.random.default_rng(17)
    X, query = rng.normal(size=(35, 4)), rng.normal(size=(7, 4))
    for ours, reference, y in [(scratch.KNNClassifier, KNeighborsClassifier, np.arange(35) % 3), (scratch.KNNRegressor, KNeighborsRegressor, rng.normal(size=35))]:
        params = dict(n_neighbors=5, metric=metric, weights=weights)
        a, b = ours(**params).fit(X, y), reference(**params, algorithm="brute").fit(X, y)
        np.testing.assert_allclose(a.predict(query), b.predict(query))
        if hasattr(a, "predict_proba"):
            np.testing.assert_allclose(a.predict_proba(query), b.predict_proba(query))


def test_manual_distances():
    for metric, expected in [("euclidean", 5), ("manhattan", 7), ("chebyshev", 4), ("hamming", 1)]:
        np.testing.assert_allclose(scratch.distances([[4, 6]], [1, 2], metric), [expected])
    np.testing.assert_allclose(scratch.distances([[1, 0]], [0, 1], "cosine"), [1])


def test_ties_and_exact_duplicates():
    model = scratch.KNNClassifier(2).fit([[0], [2]], ["B", "A"])
    assert model.predict([[1]])[0] == "A"
    model = scratch.KNNClassifier(1).fit([[0], [2]], ["B", "A"])
    assert model.predict([[1]])[0] == "B"
    X = [[0], [0], [3]]
    np.testing.assert_allclose(scratch.KNNRegressor(3, "distance").fit(X, [10, 20, 90]).predict([[0]]), [15])
    np.testing.assert_allclose(scratch.KNNClassifier(3, "distance").fit(X, [0, 1, 1]).predict_proba([[0]]), [[0.5, 0.5]])


@pytest.mark.parametrize("k", [0, -1, 4, 1.5, True])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        scratch.KNNClassifier(k).fit([[0], [1], [2]], [0, 1, 1])


def test_invalid_inputs_and_unfitted():
    with pytest.raises(RuntimeError):
        scratch.KNNClassifier().predict([[1]])
    model = scratch.KNNClassifier(1).fit([[0], [1]], [0, 1])
    for bad in [[], [1], [[np.nan]], [[np.inf]], [[1, 2]]]:
        with pytest.raises(ValueError):
            model.predict(bad)
    with pytest.raises(ValueError):
        scratch.KNNRegressor(1).fit([[0]], [np.nan])
    with pytest.raises(ValueError):
        scratch.distances([[0, 0]], [1, 0], "cosine")
