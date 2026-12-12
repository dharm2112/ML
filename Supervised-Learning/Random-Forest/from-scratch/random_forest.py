"""Pure NumPy forests: bootstrap, random-subspace nodes, aggregation and OOB."""
from __future__ import annotations
import warnings
import numpy as np
from tree import DecisionTreeClassifierScratch, DecisionTreeRegressorScratch, resolve_features


def bootstrap_indices(n, size, rng):
    """Return sampled indices (with replacement) and complementary OOB indices."""
    selected = rng.integers(0, n, size=size)
    oob = np.setdiff1d(np.arange(n), np.unique(selected))
    return selected, oob


class _Forest:
    def __init__(self, n_estimators=20, max_depth=5, max_features="sqrt", bootstrap=True,
                 max_samples=None, min_samples_leaf=1, random_state=42, oob_score=False):
        self.n_estimators, self.max_depth, self.max_features = n_estimators, max_depth, max_features
        self.bootstrap, self.max_samples = bootstrap, max_samples
        self.min_samples_leaf, self.random_state, self.oob_score = min_samples_leaf, random_state, oob_score

    def fit(self, X, y):
        X = DecisionTreeClassifierScratch._matrix(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must contain one target per row")
        if isinstance(self.n_estimators, bool) or not isinstance(self.n_estimators, (int, np.integer)) or self.n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer")
        if not isinstance(self.bootstrap, bool) or not isinstance(self.oob_score, bool):
            raise ValueError("bootstrap and oob_score must be boolean")
        if not self.bootstrap and (self.oob_score or self.max_samples is not None):
            raise ValueError("OOB/max_samples require bootstrap=True")
        size = len(X)
        if self.max_samples is not None:
            value = self.max_samples
            if isinstance(value, bool):
                raise ValueError("Invalid max_samples")
            if isinstance(value, (int, np.integer)) and 1 <= value <= len(X):
                size = int(value)
            elif isinstance(value, (float, np.floating)) and 0 < value <= 1:
                size = max(1, round(value * len(X)))
            else:
                raise ValueError("max_samples must be integer 1..n or fraction (0,1]")
        resolve_features(self.max_features, X.shape[1])
        self.classification_ = isinstance(self, RandomForestClassifierScratch)
        tree_type = DecisionTreeClassifierScratch if self.classification_ else DecisionTreeRegressorScratch
        # Validate all targets, even if a bad row would be omitted by bootstrapping.
        tree_type(max_depth=0).fit(X, y)
        self.classes_ = np.unique(y) if self.classification_ else None
        self.n_features_in_ = X.shape[1]
        self.estimators_, self.bootstrap_indices_, self.oob_indices_ = [], [], []
        for attr in ["oob_prediction_", "oob_decision_function_", "oob_counts_", "oob_score_", "oob_coverage_"]:
            if hasattr(self, attr):
                delattr(self, attr)
        rng = np.random.default_rng(self.random_state)
        for _ in range(self.n_estimators):
            selected, oob = bootstrap_indices(len(X), size, rng) if self.bootstrap else (np.arange(len(X)), np.array([], dtype=int))
            tree = tree_type(max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                             max_features=self.max_features, random_state=int(rng.integers(0, 2**31 - 1)))
            tree.fit(X[selected], y[selected])
            self.estimators_.append(tree)
            self.bootstrap_indices_.append(selected)
            self.oob_indices_.append(oob)
        if self.oob_score:
            self._compute_oob(X, y)
        return self

    def _validate_query(self, X):
        if not getattr(self, "estimators_", None):
            raise RuntimeError("Call fit before prediction")
        X = DecisionTreeClassifierScratch._matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature count differs from training")
        return X

    def _aligned_proba(self, tree, X):
        output = np.zeros((len(X), len(self.classes_)))
        indices = np.searchsorted(self.classes_, tree.classes_)
        output[:, indices] = tree.predict_proba(X)
        return output

    def _compute_oob(self, X, y):
        counts = np.zeros(len(X), dtype=int)
        shape = (len(X), len(self.classes_)) if self.classification_ else (len(X),)
        sums = np.zeros(shape)
        for tree, indices in zip(self.estimators_, self.oob_indices_):
            if len(indices):
                sums[indices] += self._aligned_proba(tree, X[indices]) if self.classification_ else tree.predict(X[indices])
                counts[indices] += 1
        valid = counts > 0
        self.oob_counts_, self.oob_coverage_ = counts, float(valid.mean())
        predictions = np.full(shape, np.nan)
        if self.classification_:
            predictions[valid] = sums[valid] / counts[valid, None]
            self.oob_decision_function_ = predictions
            self.oob_score_ = float(np.mean(self.classes_[predictions[valid].argmax(axis=1)] == y[valid])) if valid.any() else np.nan
        else:
            predictions[valid] = sums[valid] / counts[valid]
            self.oob_prediction_ = predictions
            denom = np.sum((y[valid] - np.mean(y[valid])) ** 2) if valid.any() else 0
            self.oob_score_ = float(1 - np.sum((y[valid] - predictions[valid]) ** 2) / denom) if valid.sum() >= 2 and denom > 0 else np.nan
        if not valid.all():
            warnings.warn("Some rows have no OOB predictions; scores use covered rows only", UserWarning)


class RandomForestClassifierScratch(_Forest):
    def predict_proba(self, X):
        X = self._validate_query(X)
        return np.mean([self._aligned_proba(tree, X) for tree in self.estimators_], axis=0)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[proba.argmax(axis=1)]

    def predict_hard(self, X):
        X = self._validate_query(X)
        votes = np.array([tree.predict(X) for tree in self.estimators_])
        counts = np.column_stack([(votes == label).sum(axis=0) for label in self.classes_])
        return self.classes_[counts.argmax(axis=1)]


class RandomForestRegressorScratch(_Forest):
    def __init__(self, **kwargs):
        kwargs.setdefault("max_features", 1.0)
        super().__init__(**kwargs)

    def predict(self, X):
        X = self._validate_query(X)
        return np.mean([tree.predict(X) for tree in self.estimators_], axis=0)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    X = rng.normal(size=(50, 3))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    forest = RandomForestClassifierScratch(n_estimators=20, oob_score=True).fit(X, y)
    print("Soft / hard predictions:", forest.predict(X[:5]), forest.predict_hard(X[:5]))
    print("OOB accuracy / coverage:", forest.oob_score_, forest.oob_coverage_)
    regression = RandomForestRegressorScratch(n_estimators=15, oob_score=True).fit(X, X[:, 0] * 3 + X[:, 1])
    print("Regression predictions / OOB R2:", regression.predict(X[:3]), regression.oob_score_)
