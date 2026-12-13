import sys
from pathlib import Path
import numpy as np
import pytest
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "from-scratch"))
from linear_svm import LinearSVMScratch, hinge_loss, objective_gradient


def test_loss():
    np.testing.assert_allclose(hinge_loss([1, 1, -1, -1], [2, 0.5, 0, 2]), [0, 0.5, 1, 3])


def test_gradient_away_from_kink():
    X, y = np.array([[1., 2.], [2., 1.], [-1., -3.]]), np.array([-1, 1, -1])
    theta = np.array([0.5, 0.3, -0.1])
    def evaluate(t):
        return objective_gradient(X, y, t[:2], t[2], 0.7)
    _, dw, db = evaluate(theta)
    eps = 1e-6
    numeric = [(evaluate(theta + delta)[0] - evaluate(theta - delta)[0]) / (2 * eps)
               for delta in np.eye(3) * eps]
    np.testing.assert_allclose(np.r_[dw, db], numeric, atol=1e-7)


def test_known_margin_and_reference():
    X = np.array([[-2], [-1], [1], [2]])
    y = ["a", "a", "b", "b"]
    model = LinearSVMScratch().fit(X, y)
    assert model.w_[0] == pytest.approx(1, abs=0.005)
    assert model.b_ == pytest.approx(0)
    np.testing.assert_array_equal(model.margin_indices_, [1, 2])
    query = [[-0.1], [0.1], [10]]
    np.testing.assert_array_equal(model.predict(query), SVC(kernel="linear").fit(X, y).predict(query))


def test_overlapping_and_refit():
    model = LinearSVMScratch().fit([[1], [1]], [-1, 1])
    assert model.objective_ == pytest.approx(1)
    model.fit([[-1], [1]], [5, 9])
    assert model.predict([[1]])[0] == 9
    with pytest.raises(ValueError):
        model.predict([[1, 2]])


@pytest.mark.parametrize("params", [dict(C=0), dict(C=np.inf), dict(epochs=False), dict(learning_rate=-1)])
def test_invalid_parameters(params):
    with pytest.raises(ValueError):
        LinearSVMScratch(**params).fit([[0], [1]], [0, 1])


@pytest.mark.parametrize("X,y", [([[1]], [1]), ([[0], [1], [2]], [0, 1, 2]), ([[np.inf], [2]], [1, 2]), ([[0], [1]], [1, np.nan])])
def test_bad_data(X, y):
    with pytest.raises(ValueError):
        LinearSVMScratch().fit(X, y)


def test_unfitted():
    with pytest.raises(RuntimeError):
        LinearSVMScratch().predict([[1]])
