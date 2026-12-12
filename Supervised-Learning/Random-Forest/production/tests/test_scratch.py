"""Numerical aggregation, OOB exclusion, reproducibility and reference checks."""
from pathlib import Path
import sys
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "from-scratch"))
from random_forest import RandomForestClassifierScratch as Classifier, RandomForestRegressorScratch as Regressor, bootstrap_indices
from tree import DecisionTreeClassifierScratch, resolve_features


def test_bootstrap_and_oob_partition():
    selected, oob = bootstrap_indices(20, 20, np.random.default_rng(42))
    assert len(selected) == 20
    assert len(np.unique(selected)) < 20
    assert not set(selected) & set(oob)
    assert set(selected) | set(oob) == set(range(20))


@pytest.mark.parametrize("value,expected", [(None, 9), ("sqrt", 3), ("log2", 3), (0.5, 4), (1.0, 9), (2, 2)])
def test_feature_count(value, expected):
    assert resolve_features(value, 9) == expected


def test_feature_sampling_occurs_at_each_node():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(35, 5))
    tree = DecisionTreeClassifierScratch(max_features=2, random_state=42).fit(X, (X[:, 0] + X[:, 1] > 0).astype(int))
    assert len(tree.feature_subsets_) > 1
    assert all(len(set(row)) == 2 for row in tree.feature_subsets_)
    assert len({tuple(row) for row in tree.feature_subsets_}) > 1


def test_missing_class_alignment_reproducibility():
    X = np.arange(12)[:, None]
    y = np.array(["A"] * 10 + ["B", "C"])
    model = Classifier(n_estimators=12, max_samples=4, max_depth=2).fit(X, y)
    twin = Classifier(n_estimators=12, max_samples=4, max_depth=2).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X), twin.predict_proba(X))
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1)
    assert any(len(tree.classes_) < 3 for tree in model.estimators_)
    for left, right in zip(model.bootstrap_indices_, twin.bootstrap_indices_):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("classification", [True, False])
def test_oob_predictions_use_only_excluded_rows(classification):
    X = np.arange(15)[:, None]
    y = np.arange(15) % 2 if classification else np.arange(15, dtype=float)
    cls = Classifier if classification else Regressor
    model = cls(n_estimators=20, max_depth=2, oob_score=True).fit(X, y)
    for i in range(len(X)):
        eligible = [tree for tree, sample in zip(model.estimators_, model.bootstrap_indices_) if i not in sample]
        assert len(eligible) == model.oob_counts_[i]
        values = [model._aligned_proba(tree, X[i:i+1])[0] if classification else tree.predict(X[i:i+1])[0] for tree in eligible]
        actual = model.oob_decision_function_[i] if classification else model.oob_prediction_[i]
        np.testing.assert_allclose(actual, np.mean(values, axis=0))


def test_uncovered_oob_is_nan_not_class_zero():
    with pytest.warns(UserWarning, match="no OOB"):
        model = Classifier(n_estimators=1, oob_score=True).fit([[0]], ["only"])
    assert model.oob_coverage_ == 0
    assert np.isnan(model.oob_score_)
    assert np.isnan(model.oob_decision_function_).all()


@pytest.mark.parametrize("ours,reference,y", [(Classifier, RandomForestClassifier, [0, 0, 0, 1, 1, 1]), (Regressor, RandomForestRegressor, [1., 1., 1., 9., 9., 9.])])
def test_controlled_no_bootstrap_sklearn_parity(ours, reference, y):
    X = np.arange(6)[:, None]
    params = dict(n_estimators=3, bootstrap=False, max_features=1.0, max_depth=1, random_state=42)
    a, b = ours(**params).fit(X, y), reference(**params).fit(X, y)
    np.testing.assert_allclose(a.predict([[1], [4]]), b.predict([[1], [4]]))
    if ours == Classifier:
        np.testing.assert_allclose(a.predict_proba([[1], [4]]), b.predict_proba([[1], [4]]))


def test_hard_and_soft_voting_can_disagree():
    class Stub:
        classes_ = np.array([0, 1])
        def __init__(self, probability):
            self.probability = probability
        def predict_proba(self, X):
            return np.tile(self.probability, (len(X), 1))
        def predict(self, X):
            return self.predict_proba(X).argmax(axis=1)
    model = Classifier()
    model.classes_, model.n_features_in_ = np.array([0, 1]), 1
    model.estimators_ = [Stub([0.51, 0.49]), Stub([0.51, 0.49]), Stub([0.01, 0.99])]
    assert model.predict([[0]])[0] == 1
    assert model.predict_hard([[0]])[0] == 0


@pytest.mark.parametrize("params", [dict(n_estimators=0), dict(n_estimators=True), dict(max_samples=0), dict(max_samples=2.0), dict(max_samples=True), dict(max_features=0), dict(max_features="wrong"), dict(bootstrap=False, oob_score=True), dict(bootstrap=False, max_samples=2), dict(min_samples_leaf=0)])
def test_invalid_parameters(params):
    with pytest.raises(ValueError):
        Classifier(**params).fit([[0], [1]], [0, 1])


def test_invalid_inputs_and_refit():
    model = Classifier(n_estimators=2)
    with pytest.raises(RuntimeError):
        model.predict([[0]])
    for X, y in [([], []), ([[np.nan]], [0]), ([[1]], [0, 1]), ([[1]], [np.nan])]:
        with pytest.raises(ValueError):
            model.fit(X, y)
    model.fit([[0], [1]], [0, 1])
    with pytest.raises(ValueError):
        model.predict([[0, 1]])
    model.fit([[0], [1]], ["A", "A"])
    assert model.predict([[0]])[0] == "A"
