from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn import naive_bayes as reference
from sklearn.datasets import load_iris

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "from-scratch"))
from naive_bayes import GaussianNB, MultinomialNB, BernoulliNB


@pytest.mark.parametrize("cls", [GaussianNB, MultinomialNB, BernoulliNB])
def test_multiclass_parity(cls):
    X, y = load_iris(return_X_y=True)
    if cls is BernoulliNB:
        X = (X > X.mean(axis=0)).astype(int)
    labels = np.array(["a", "b", "c"])[y]
    mine = cls().fit(X, labels)
    library = getattr(reference, cls.__name__)().fit(X, labels)
    np.testing.assert_allclose(mine.predict_log_proba(X), library.predict_log_proba(X), atol=1e-10)
    np.testing.assert_allclose(mine.predict_proba(X).sum(axis=1), 1)
    np.testing.assert_array_equal(mine.predict(X), library.predict(X))


def test_log_space_and_smoothing():
    model = MultinomialNB(.5).fit([[3, 0], [0, 2], [0, 1]], [0, 1, 1])
    np.testing.assert_allclose(np.exp(model.feature_log_prob_[0]), [.875, .125])
    np.testing.assert_allclose(model.predict_proba([[0, 0]]), [[1/3, 2/3]])
    assert np.isfinite(model.predict_log_proba([[100000, 1]])).all()


def test_absence_counts():
    model = BernoulliNB().fit([[1], [1], [0], [0]], [0, 0, 1, 1])
    np.testing.assert_allclose(model.predict_proba([[0]]), [[.25, .75]])


def test_constant():
    model = GaussianNB().fit([[2], [2], [2]], [0, 0, 1])
    np.testing.assert_allclose(model.predict_proba([[2]]), [[2/3, 1/3]])


@pytest.mark.parametrize("model,X", [
    (GaussianNB(), [[np.nan]]), (GaussianNB(0), [[1]]),
    (MultinomialNB(), [[-1]]), (MultinomialNB(0), [[0]]),
    (BernoulliNB(), [[2]]), (BernoulliNB(), []),
])
def test_invalid(model, X):
    with pytest.raises(ValueError):
        model.fit(X, [0])


def test_shape():
    model = GaussianNB()
    with pytest.raises(RuntimeError):
        model.predict([[1]])
    with pytest.raises(ValueError):
        model.fit([[1]], [1, 2])
    with pytest.raises(ValueError):
        model.fit([[1]], [1]).predict([[1, 2]])
