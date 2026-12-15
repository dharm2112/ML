"""Stage-wise regression and binary classification. Only CART comes from sklearn."""
import numpy as np
from sklearn.tree import DecisionTreeRegressor


def sigmoid(score):
    return np.exp(-np.logaddexp(0., -score))


def features(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not X.size or not np.isfinite(X).all():
        raise ValueError("Expected a finite, nonempty matrix")
    return X


class Boost:
    def __init__(self, loss="squared", stages=30, rate=.1, depth=2, quantile=.9):
        if loss not in ("squared", "absolute", "quantile", "log"):
            raise ValueError("Unknown loss")
        if not all(type(v) is int and v > 0 for v in (stages, depth)):
            raise ValueError("Use positive integers for stages and depth")
        if not 0 < rate <= 1 or not 0 < quantile < 1:
            raise ValueError("Require 0 < rate <= 1 and 0 < quantile < 1")
        self.loss, self.stages, self.rate = loss, stages, rate
        self.depth, self.quantile = depth, quantile

    def _initial(self, y):
        if self.loss == "log":
            if not np.array_equal(np.unique(y), [0, 1]):
                raise ValueError("Binary training requires both labels 0 and 1")
            return np.log(y.mean() / (1 - y.mean()))
        if self.loss == "squared":
            return y.mean()
        return np.quantile(y, .5 if self.loss == "absolute" else self.quantile)

    def _direction(self, y, score):
        r = y - score
        if self.loss == "log":
            return y - sigmoid(score)
        if self.loss == "absolute":
            return np.sign(r)
        if self.loss == "quantile":
            return np.where(r == 0, 0., self.quantile - (r < 0))
        return r

    def _step(self, y, score):
        if self.loss == "log":
            p = sigmoid(score)
            curvature = (p * (1 - p)).sum()
            return (y - p).sum() / curvature if curvature > 1e-12 else 0.
        return self._initial(y - score)

    def fit(self, X, y):
        X, y = features(X), np.asarray(y, dtype=float)
        if y.shape != (len(X),) or not np.isfinite(y).all():
            raise ValueError("Expected one finite target per row")
        self.initial_ = self._initial(y)
        self.width_ = X.shape[1]
        score = np.full(len(X), self.initial_)
        self.trees_ = []
        for i in range(self.stages):
            direction = self._direction(y, score)
            tree = DecisionTreeRegressor(max_depth=self.depth, random_state=i)
            tree.fit(X, direction)
            leaf = tree.apply(X)
            # The split targets and optimal leaf predictions can differ.
            values = np.zeros(tree.tree_.node_count)
            for node in np.unique(leaf):
                mask = leaf == node
                values[node] = self._step(y[mask], score[mask])
            self.trees_.append((tree, values))
            score += self.rate * values[leaf]
        return self

    def staged_scores(self, X):
        if not hasattr(self, "trees_"):
            raise RuntimeError("Fit the ensemble first")
        X = features(X)
        if X.shape[1] != self.width_:
            raise ValueError("Unexpected input width")
        score = np.full(len(X), self.initial_)
        for tree, values in self.trees_:
            score += self.rate * values[tree.apply(X)]
            yield score.copy()

    def decision_function(self, X):
        for score in self.staged_scores(X):
            pass
        return score

    def predict_proba(self, X):
        if self.loss != "log":
            raise ValueError("Probabilities require binary log loss")
        p = sigmoid(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        score = self.decision_function(X)
        return (score >= 0).astype(int) if self.loss == "log" else score


if __name__ == "__main__":
    X = np.arange(4)[:, None]
    for loss, y in [("squared", [2, 4, 8, 10]), ("log", [0, 0, 1, 1])]:
        model = Boost(loss, stages=2, rate=.5, depth=1).fit(X, y)
        print(loss, "initial", model.initial_, "stages", list(model.staged_scores(X)))
        print("Final", model.predict(X))
    rng = np.random.default_rng(42)
    X = rng.normal(size=(500, 2))
    y = X[:, 0]**2 - X[:, 1] + rng.normal(scale=.1, size=500)
    for loss in ["squared", "absolute", "quantile", "log"]:
        target = (y > 0).astype(int) if loss == "log" else y
        model = Boost(loss).fit(X[:400], target[:400])
        error = target[400:] - model.predict(X[400:])
        if loss == "log":
            print(loss, "accuracy", np.mean(error == 0))
        elif loss == "quantile":
            print(loss, "pinball", np.maximum(.9 * error, -.1 * error).mean())
        else:
            print(loss, "MAE", np.abs(error).mean())
