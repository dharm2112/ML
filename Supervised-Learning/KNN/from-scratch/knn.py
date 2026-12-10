"""Readable NumPy KNN with deterministic ties and exact-match weighting."""
from __future__ import annotations

import numpy as np


def distances(X, query, metric="euclidean", p=2):
    """Distance from each row to a query; cosine requires nonzero vectors."""
    X, query = np.asarray(X, dtype=float), np.asarray(query, dtype=float)
    delta = np.abs(X - query)
    if metric == "euclidean":
        return np.sqrt(np.sum(delta ** 2, axis=1))
    if metric == "manhattan":
        return delta.sum(axis=1)
    if metric == "minkowski":
        if not np.isfinite(p) or p < 1:
            raise ValueError("p must be finite and >= 1")
        return (delta ** p).sum(axis=1) ** (1 / p)
    if metric == "chebyshev":
        return delta.max(axis=1)
    if metric == "hamming":
        return (X != query).mean(axis=1)
    if metric == "cosine":
        norms = np.linalg.norm(X, axis=1) * np.linalg.norm(query)
        if np.any(norms == 0):
            raise ValueError("Cosine distance is undefined for zero vectors")
        return np.clip(1 - X @ query / norms, 0, 2)
    raise ValueError(f"Unknown metric: {metric}")


class _KNN:
    def __init__(self, n_neighbors=5, weights="uniform", metric="euclidean", p=2):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric
        self.p = p

    @staticmethod
    def _matrix(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or 0 in X.shape or not np.isfinite(X).all():
            raise ValueError("X must be a nonempty, finite 2D numeric matrix")
        return X

    def fit(self, X, y):
        X = self._matrix(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must be a vector with one target per row")
        if isinstance(self.n_neighbors, bool) or not isinstance(self.n_neighbors, (int, np.integer)) or not 1 <= self.n_neighbors <= len(X):
            raise ValueError("n_neighbors must be an integer between 1 and training size")
        if self.weights not in ("uniform", "distance"):
            raise ValueError("weights must be uniform or distance")
        distances(X, X[0], self.metric, self.p)
        if isinstance(self, KNNRegressor):
            y = y.astype(float)
            if not np.isfinite(y).all():
                raise ValueError("Regression targets must be finite")
        elif y.dtype.kind not in "biufUS" or (y.dtype.kind in "f" and not np.isfinite(y).all()):
            raise ValueError("Classification labels must be finite numbers or strings")
        self.X_, self.y_ = X.copy(), y.copy()
        self.classes_ = np.unique(y)
        return self

    def kneighbors(self, X):
        if not hasattr(self, "X_"):
            raise RuntimeError("Call fit before prediction")
        X = self._matrix(X)
        if X.shape[1] != self.X_.shape[1]:
            raise ValueError("Feature count differs from training")
        indices, values = [], []
        for query in X:
            d = distances(self.X_, query, self.metric, self.p)
            # Stable sort: training row order breaks equal-distance cutoff ties.
            idx = np.argsort(d, kind="stable")[:self.n_neighbors]
            indices.append(idx)
            values.append(d[idx])
        return np.asarray(values), np.asarray(indices)

    def _neighbors_and_weights(self, X):
        d, idx = self.kneighbors(X)
        w = np.ones_like(d)
        if self.weights == "distance":
            for row in range(len(d)):
                zero = d[row] == 0
                # If exact matches exist, only those matches receive weight.
                w[row] = zero.astype(float) if zero.any() else 1 / d[row]
        return self.y_[idx], w


class KNNClassifier(_KNN):
    """Multiclass voting; equal vote totals choose the smallest sorted label."""
    def predict_proba(self, X):
        labels, w = self._neighbors_and_weights(X)
        votes = np.column_stack([(w * (labels == c)).sum(axis=1) for c in self.classes_])
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]


class KNNRegressor(_KNN):
    """Single-target local averaging, optionally weighted by inverse distance."""
    def predict(self, X):
        targets, w = self._neighbors_and_weights(X)
        return (targets * w).sum(axis=1) / w.sum(axis=1)


if __name__ == "__main__":
    X = [[0, 0], [2, 0], [0, 3]]
    query = [[1, 0]]
    print("Distances:", distances(X, query[0]))
    print("Class:", KNNClassifier(3).fit(X, ["A", "A", "B"]).predict(query))
    print("Regression:", KNNRegressor(3).fit(X, [10, 20, 40]).predict(query))
