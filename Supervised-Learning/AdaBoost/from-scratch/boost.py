"""Discrete binary AdaBoost with exhaustive weighted-error stumps."""
import numpy as np


def stump(x, y, w):
    best = np.inf
    for j, column in enumerate(x.T):
        values = np.unique(column)
        cuts = values[:-1] / 2 + values[1:] / 2
        for cut in np.append(cuts, np.inf):  # Include constant predictions.
            for sign in (1, -1):
                h = np.where(column <= cut, -sign, sign)
                error = w[h != y].sum()
                if error < best:
                    best, rule, output = error, (j, float(cut), sign), h
    return best, rule, output


class Boost:
    def __init__(self, rounds=3, rate=1.0):
        if not isinstance(rounds, int) or rounds < 1 or not 0 < rate <= 1:
            raise ValueError("Use positive rounds and a rate in (0, 1]")
        self.rounds, self.rate = rounds, rate

    def fit(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if (x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all()
                or y.shape != (len(x),) or set(y) != {-1, 1}):
            raise ValueError("Expected finite 2D features and both -1 and +1")
        self.width = x.shape[1]
        self.steps = []
        w = np.full(len(y), 1 / len(y))
        self.weights = [w]
        for _ in range(self.rounds):
            error, rule, h = stump(x, y, w)
            if error >= .5 - 1e-14:
                if not self.steps:
                    raise ValueError("No better-than-chance stump")
                break
            safe = max(error, np.finfo(float).eps)
            alpha = self.rate * .5 * np.log((1 - safe) / safe)
            self.steps.append((rule, error, alpha))
            w = w * np.exp(-alpha * y * h)
            w /= w.sum()
            self.weights.append(w)
            if error == 0:
                break
        return self

    def decision_function(self, x):
        x = np.asarray(x, float)
        if not getattr(self, "steps", None):
            raise ValueError("Fit first")
        if x.ndim != 2 or x.shape[1] != self.width or not np.isfinite(x).all():
            raise ValueError("Invalid feature matrix")
        score = np.zeros(len(x))
        for (j, cut, sign), _, alpha in self.steps:
            score += alpha * np.where(x[:, j] <= cut, -sign, sign)
        return score

    def predict(self, x):
        return np.where(self.decision_function(x) >= 0, 1, -1)


if __name__ == "__main__":
    x = np.arange(1, 6)[:, None]
    model = Boost().fit(x, [-1, -1, 1, -1, 1])
    for step, weights in zip(model.steps, model.weights[1:]):
        rule, error, alpha = step
        print(rule, round(error, 4), round(alpha, 4), weights.round(4))
    print(model.decision_function(x).round(4), model.predict(x))
