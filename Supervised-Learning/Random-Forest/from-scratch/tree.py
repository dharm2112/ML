"""NumPy CART adapted from the Decision-Tree module with per-node feature sampling."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def impurity(y, criterion="gini"):
    """Node impurity; entropy uses base 2 and ignores zero-probability classes."""
    y = np.asarray(y)
    if y.ndim != 1 or len(y) == 0:
        raise ValueError("y must be a nonempty vector")
    if criterion in ("squared_error", "absolute_error"):
        values = y.astype(float)
        if not np.isfinite(values).all():
            raise ValueError("Targets must be finite")
        if criterion == "squared_error":
            return float(np.mean((values - values.mean()) ** 2))
        return float(np.mean(np.abs(values - np.median(values))))
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    if criterion == "gini":
        return float(1 - np.sum(p ** 2))
    if criterion == "entropy":
        return float(-np.sum(p * np.log2(p)))
    if criterion == "classification_error":
        return float(1 - p.max())
    raise ValueError(f"Unknown criterion: {criterion}")


def information_gain(y, left_mask, criterion="entropy"):
    """Local parent impurity minus sample-count-weighted child impurity."""
    y, mask = np.asarray(y), np.asarray(left_mask)
    if y.ndim != 1 or mask.shape != y.shape or mask.dtype != bool or not len(y):
        raise ValueError("Provide a nonempty target vector and matching boolean mask")
    if mask.all() or not mask.any():
        return 0.0
    fraction = mask.mean()
    return impurity(y, criterion) - fraction * impurity(y[mask], criterion) - (1 - fraction) * impurity(y[~mask], criterion)


@dataclass
class Node:
    value: object
    n_samples: int
    impurity: float
    probabilities: np.ndarray | None = None
    feature: int | None = None
    threshold: float | None = None
    left: Node | None = None
    right: Node | None = None


class _Tree:
    def __init__(self, criterion, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, min_impurity_decrease=0.0, max_features=None, random_state=42):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.random_state = random_state

    @staticmethod
    def _matrix(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or 0 in X.shape or not np.isfinite(X).all():
            raise ValueError("X must be a nonempty, finite, numeric 2D matrix")
        return X

    def fit(self, X, y):
        X, y = self._matrix(X), np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must contain one target per training row")
        for name, minimum in [("min_samples_split", 2), ("min_samples_leaf", 1)]:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.max_depth is not None and (isinstance(self.max_depth, bool) or not isinstance(self.max_depth, (int, np.integer)) or self.max_depth < 0):
            raise ValueError("max_depth must be None or a nonnegative integer")
        if not np.isfinite(self.min_impurity_decrease) or self.min_impurity_decrease < 0:
            raise ValueError("min_impurity_decrease must be finite and nonnegative")
        self.classification_ = isinstance(self, DecisionTreeClassifierScratch)
        allowed = ("gini", "entropy") if self.classification_ else ("squared_error", "absolute_error")
        if self.criterion not in allowed:
            raise ValueError(f"criterion must be one of {allowed}")
        if self.classification_:
            if y.dtype.kind not in "biufUS" or (y.dtype.kind == "f" and not np.isfinite(y).all()):
                raise ValueError("Labels must be finite numbers or strings")
            self.classes_, y = np.unique(y, return_inverse=True)
        else:
            y = y.astype(float)
            if not np.isfinite(y).all():
                raise ValueError("Regression targets must be finite")
        self.n_features_in_, self.n_samples_ = X.shape[1], len(X)
        self.feature_count_ = resolve_features(self.max_features, X.shape[1])
        self.rng_ = np.random.default_rng(self.random_state)
        self.feature_subsets_ = []
        self.root_ = self._grow(X, y, depth=0)
        return self

    def _grow(self, X, y, depth):
        node_impurity = impurity(y, self.criterion)
        if self.classification_:
            counts = np.bincount(y, minlength=len(self.classes_))
            probabilities = counts / len(y)
            value = self.classes_[counts.argmax()]
        else:
            probabilities = None
            value = float(np.median(y) if self.criterion == "absolute_error" else np.mean(y))
        node = Node(value, len(y), node_impurity, probabilities)
        if (node_impurity <= 1e-15 or len(y) < self.min_samples_split
                or (self.max_depth is not None and depth >= self.max_depth)):
            return node
        best_gain, best = 0.0, None
        candidates = np.sort(self.rng_.choice(X.shape[1], self.feature_count_, replace=False))
        self.feature_subsets_.append(candidates.copy())
        for feature in candidates:
            unique = np.unique(X[:, feature])
            # Midpoints between distinct values; strict improvement makes ties stable.
            for low, high in zip(unique[:-1], unique[1:]):
                threshold = low / 2 + high / 2
                if threshold >= high:  # Adjacent floats can round a midpoint upward.
                    threshold = low
                left = X[:, feature] <= threshold
                if min(left.sum(), (~left).sum()) < self.min_samples_leaf:
                    continue
                gain = information_gain(y, left, self.criterion)
                if gain > best_gain + 1e-15:
                    best_gain, best = gain, (feature, threshold, left)
        # Match the globally weighted interpretation of min_impurity_decrease.
        if best is None or len(y) / self.n_samples_ * best_gain < self.min_impurity_decrease:
            return node
        feature, threshold, left = best
        node.feature, node.threshold = feature, float(threshold)
        node.left = self._grow(X[left], y[left], depth + 1)
        node.right = self._grow(X[~left], y[~left], depth + 1)
        return node

    def _leaves(self, X):
        if not hasattr(self, "root_"):
            raise RuntimeError("Call fit before prediction")
        X = self._matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature count differs from training")
        leaves = []
        for row in X:
            node = self.root_
            while node.feature is not None:
                node = node.left if row[node.feature] <= node.threshold else node.right
            leaves.append(node)
        return leaves

    def predict(self, X):
        return np.asarray([node.value for node in self._leaves(X)])

    def export_text(self):
        """ASCII tree visualization, including split rules and leaf predictions."""
        if not hasattr(self, "root_"):
            raise RuntimeError("Call fit before exporting")
        lines = []

        def visit(node, prefix=""):
            if node.feature is None:
                lines.append(f"{prefix}predict {node.value!r} (n={node.n_samples})")
                return
            lines.append(f"{prefix}X[{node.feature}] <= {node.threshold:.6g}")
            visit(node.left, prefix + "  yes: ")
            visit(node.right, prefix + "  no:  ")

        visit(self.root_)
        return "\n".join(lines)


class DecisionTreeClassifierScratch(_Tree):
    def __init__(self, criterion="gini", **kwargs):
        super().__init__(criterion, **kwargs)

    def predict_proba(self, X):
        return np.asarray([leaf.probabilities for leaf in self._leaves(X)])


class DecisionTreeRegressorScratch(_Tree):
    def __init__(self, criterion="squared_error", **kwargs):
        super().__init__(criterion, **kwargs)


def resolve_features(value, count):
    if value is None:
        return count
    if isinstance(value, str):
        if value == "sqrt":
            return max(1, int(np.sqrt(count)))
        if value == "log2":
            return max(1, int(np.log2(count)))
    elif not isinstance(value, bool):
        if isinstance(value, (int, np.integer)) and 1 <= value <= count:
            return int(value)
        if isinstance(value, (float, np.floating)) and 0 < value <= 1:
            return max(1, int(value * count))
    raise ValueError("max_features must be None, sqrt, log2, integer 1..d or fraction (0,1]")


if __name__ == "__main__":
    X = [[1], [2], [3], [4], [5], [6]]
    model = DecisionTreeClassifierScratch(max_depth=2).fit(X, [0, 0, 0, 1, 1, 1])
    print(model.export_text())
    print("Predictions:", model.predict([[2.5], [5.5]]))
    regression = DecisionTreeRegressorScratch(max_depth=1).fit(X, [1, 2, 2, 8, 9, 10])
    print(regression.export_text())
