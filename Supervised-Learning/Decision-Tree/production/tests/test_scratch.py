"""Independent arithmetic, sklearn parity, tie rules and invalid-input checks."""
import importlib.util
from pathlib import Path
import sys
import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

spec = importlib.util.spec_from_file_location("scratch_tree", Path(__file__).resolve().parents[2] / "from-scratch" / "decision_tree.py")
scratch = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = scratch
spec.loader.exec_module(scratch)


@pytest.mark.parametrize("criterion,expected", [("gini", 0.5), ("entropy", 1.0), ("classification_error", 0.5)])
def test_impurity(criterion, expected):
    assert scratch.impurity([0, 0, 1, 1], criterion) == pytest.approx(expected)
    assert scratch.impurity([1, 1], criterion) == 0


def test_manual_gain():
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    mask = np.arange(8) < 4
    assert scratch.information_gain(y, mask) == pytest.approx(0.18872187554)
    assert scratch.information_gain(y, mask, "gini") == pytest.approx(0.125)
    y = np.array([1, 2, 3, 8, 9, 10])
    assert scratch.information_gain(y, np.arange(6) < 3, "squared_error") == pytest.approx(12.25)


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_classifier_sklearn_parity(criterion):
    X = np.arange(12, dtype=float)[:, None]
    y = np.array(["A"] * 4 + ["B"] * 4 + ["C"] * 4)
    query = np.array([[0], [3.25], [5], [8], [20]])
    ours = scratch.DecisionTreeClassifierScratch(criterion=criterion, max_depth=2).fit(X, y)
    reference = DecisionTreeClassifier(criterion=criterion, max_depth=2, random_state=42).fit(X, y)
    np.testing.assert_array_equal(ours.predict(query), reference.predict(query))
    np.testing.assert_allclose(ours.predict_proba(query), reference.predict_proba(query))


@pytest.mark.parametrize("criterion", ["squared_error", "absolute_error"])
def test_regressor_sklearn_parity(criterion):
    X = np.arange(8, dtype=float)[:, None]
    y = [0, 1, 2, 3, 10, 11, 12, 13]
    ours = scratch.DecisionTreeRegressorScratch(criterion=criterion, max_depth=1).fit(X, y)
    ref = DecisionTreeRegressor(criterion=criterion, max_depth=1, random_state=42).fit(X, y)
    np.testing.assert_allclose(ours.predict([[1], [6]]), ref.predict([[1], [6]]))


def test_mean_median_and_stopping():
    X = [[1], [1], [1]]
    assert scratch.DecisionTreeRegressorScratch().fit(X, [1, 2, 100]).predict([[1]])[0] == pytest.approx(103 / 3)
    assert scratch.DecisionTreeRegressorScratch("absolute_error").fit(X, [1, 2, 100]).predict([[1]])[0] == 2
    for params in [dict(max_depth=0), dict(min_samples_split=5), dict(min_samples_leaf=3), dict(min_impurity_decrease=0.6)]:
        tree = scratch.DecisionTreeClassifierScratch(**params).fit([[0], [1], [2], [3]], [0, 0, 1, 1])
        assert tree.root_.feature is None
    tie = scratch.DecisionTreeClassifierScratch().fit([[0], [0]], ["B", "A"])
    assert tie.predict([[0]])[0] == "A"
    assert "predict" in tie.export_text()


def test_split_and_traversal():
    model = scratch.DecisionTreeClassifierScratch().fit([[0], [1], [2], [3]], [0, 0, 1, 1])
    assert model.root_.threshold == 1.5
    np.testing.assert_array_equal(model.predict([[1.5], [1.5001]]), [0, 1])
    assert "yes:" in model.export_text()


def test_global_impurity_gate_and_leaf_sizes():
    X = np.arange(10)[:, None]
    y = [0] * 7 + [1, 0, 1]
    model = scratch.DecisionTreeClassifierScratch(min_impurity_decrease=0.1).fit(X, y)
    assert model.root_.feature is not None
    # The three-row child has local gain > 0.1 but global gain < 0.1.
    assert model.root_.right.feature is None
    leaf_model = scratch.DecisionTreeClassifierScratch(min_samples_leaf=3).fit(X, y)

    def check(node):
        if node.feature is None:
            assert node.n_samples >= 3
        else:
            check(node.left)
            check(node.right)

    check(leaf_model.root_)


@pytest.mark.parametrize("params", [dict(max_depth=-1), dict(max_depth=True), dict(min_samples_split=1), dict(min_samples_leaf=0), dict(min_samples_leaf=1.5), dict(min_impurity_decrease=-1), dict(criterion="wrong")])
def test_invalid_parameters(params):
    with pytest.raises(ValueError):
        scratch.DecisionTreeClassifierScratch(**params).fit([[0], [1]], [0, 1])


def test_invalid_data_and_refit():
    tree = scratch.DecisionTreeClassifierScratch()
    with pytest.raises(RuntimeError):
        tree.predict([[0]])
    for X, y in [([], []), ([[np.nan]], [0]), ([[np.inf]], [0]), ([[1]], [0, 1]), ([[1]], [[0]])]:
        with pytest.raises(ValueError):
            tree.fit(X, y)
    tree.fit([[0], [1]], [0, 1])
    with pytest.raises(ValueError):
        tree.predict([[0, 1]])
    tree.fit([[0], [1]], ["new", "new"])
    assert tree.predict([[0]])[0] == "new"
    with pytest.raises(ValueError):
        scratch.DecisionTreeRegressorScratch().fit([[0]], [np.nan])
