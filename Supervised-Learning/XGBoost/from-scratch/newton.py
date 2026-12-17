"""Small, exact, dense tree booster with explicit missing-value routing."""
from dataclasses import dataclass
import numpy as np


def sigmoid(z):
    return np.exp(-np.logaddexp(0., -z))


def derivatives(y, z, binary=False):
    if binary:
        p = sigmoid(z)
        return p - y, p * (1 - p)
    return z - y, np.ones_like(z)


def softmax_stats(y, scores):
    ex = np.exp(scores - scores.max(axis=1, keepdims=True))
    p = ex / ex.sum(axis=1, keepdims=True)
    hessian = np.array([np.diag(row) - np.outer(row, row) for row in p])
    return p - np.eye(scores.shape[1])[y], hessian


@dataclass
class Node:
    weight: float
    column: int = -1
    cut: float = 0.
    missing_left: bool = False
    left: "Node | None" = None
    right: "Node | None" = None

    def predict_one(self, row):
        if self.column < 0:
            return self.weight
        value = row[self.column]
        go_left = self.missing_left if np.isnan(value) else value < self.cut
        return (self.left if go_left else self.right).predict_one(row)


class NewtonTrees:
    def __init__(self, binary=False, rounds=12, depth=2, eta=.2, alpha=0., l2=1.,
                 gamma=0., min_child_weight=1.):
        if type(rounds) is not int or rounds < 1 or type(depth) is not int or depth < 0:
            raise ValueError("Use positive rounds and nonnegative integer depth")
        for value in (alpha, l2, gamma, min_child_weight):
            if not np.isfinite(value) or value < 0:
                raise ValueError("Invalid regularization")
        if not 0 < eta <= 1:
            raise ValueError("Use eta in (0, 1]")
        self.binary, self.rounds, self.depth, self.eta = binary, rounds, depth, eta
        self.alpha, self.l2, self.gamma, self.minimum = alpha, l2, gamma, min_child_weight

    def stats(self, g, h):
        # Return optimal weight and the positive reduction before gamma.
        G, H = g.sum(), h.sum()
        s = np.sign(G) * max(abs(G) - self.alpha, 0.)
        if H + self.l2 <= 1e-15:
            return 0., 0.
        return -s / (H + self.l2), .5 * s**2 / (H + self.l2)

    def candidates(self, X, g, h):
        parent = self.stats(g, h)[1]
        for j, column in enumerate(X.T):
            missing = np.isnan(column)
            observed = np.unique(column[~missing])
            # A cut at the smallest value can separate missing from observed.
            for cut in observed[0 if missing.any() else 1:]:
                for default_left in ([False, True] if missing.any() else [False]):
                    left = (column < cut) | (missing & default_left)
                    if not left.any() or left.all():
                        continue
                    if min(h[left].sum(), h[~left].sum()) < self.minimum:
                        continue
                    gain = (self.stats(g[left], h[left])[1] + self.stats(g[~left], h[~left])[1]
                            - parent - self.gamma)
                    yield gain, j, cut, default_left, left

    def grow(self, X, g, h, level=0):
        node = Node(self.stats(g, h)[0])
        if level >= self.depth or len(X) < 2:
            return node
        best = max(self.candidates(X, g, h), key=lambda item: item[0], default=None)
        if best is None or best[0] <= 0:
            return node
        _, node.column, node.cut, node.missing_left, left = best
        node.left = self.grow(X[left], g[left], h[left], level + 1)
        node.right = self.grow(X[~left], g[~left], h[~left], level + 1)
        return node

    @staticmethod
    def matrix(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or not X.size or np.isinf(X).any():
            raise ValueError("Expected nonempty 2D numeric features, NaN allowed")
        return X

    def fit(self, X, y):
        X, y = self.matrix(X), np.asarray(y, dtype=float)
        if y.shape != (len(X),) or not np.isfinite(y).all():
            raise ValueError("One finite label required per row")
        if self.binary and not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("Both 0 and 1 required")
        self.bias = np.log(y.mean() / (1 - y.mean())) if self.binary else y.mean()
        self.width, self.trees, self.loss = X.shape[1], [], []
        z = np.full(len(X), self.bias)
        for _ in range(self.rounds):
            g, h = derivatives(y, z, self.binary)
            tree = self.grow(X, g, h)
            z += self.eta * np.array([tree.predict_one(row) for row in X])
            self.trees.append(tree)
            loss = np.logaddexp(0, z) - y*z if self.binary else .5*(z - y)**2
            self.loss.append(float(loss.mean()))
        return self

    def margin(self, X):
        if not hasattr(self, "trees"):
            raise RuntimeError("Fit first")
        X = self.matrix(X)
        if X.shape[1] != self.width:
            raise ValueError("Wrong feature count")
        return np.array([self.bias + self.eta * sum(t.predict_one(row) for t in self.trees)
                         for row in X])

    def predict_proba(self, X):
        if not self.binary:
            raise ValueError("Use binary=True for probabilities")
        p = sigmoid(self.margin(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        z = self.margin(X)
        return (z >= 0).astype(int) if self.binary else z


if __name__ == "__main__":
    toy = np.arange(4.)[:, None]
    model = NewtonTrees(depth=1, rounds=1, eta=.5)
    g, h = derivatives(np.array([2., 4., 8., 10.]), np.full(4, 6.))
    print("Cut and gain", [(float(c), float(s)) for s, _, c, _, _ in model.candidates(toy, g, h)])
    print("One tree", model.fit(toy, [2, 4, 8, 10]).predict(toy))
    print("Multiclass gradient and Hessian", softmax_stats([1], np.zeros((1, 3))))
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 3))
    signal = X[:, 0]**2 + X[:, 1] + rng.normal(scale=.1, size=200)
    X[::9, 1] = np.nan
    for binary in (False, True):
        y = (signal > 1).astype(int) if binary else signal
        m = NewtonTrees(binary=binary).fit(X[:150], y[:150])
        pred = m.predict(X[150:])
        print("Loss", m.loss[0], m.loss[-1])
        print("Accuracy" if binary else "MAE",
              np.mean(pred == y[150:]) if binary else np.mean(abs(pred - y[150:])))
