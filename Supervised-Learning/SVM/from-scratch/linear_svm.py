"""Binary soft-margin SVM using full-batch NumPy subgradient descent."""
import numpy as np


def hinge_loss(y, scores):
    """One loss per example for signed targets."""
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    if y.ndim != 1 or scores.shape != y.shape or not np.isin(y, [-1, 1]).all():
        raise ValueError("Expected matching vectors and signed labels")
    return np.maximum(0., 1 - y * scores)


def objective_gradient(X, y, w, b, C):
    """Minimize (||w||²/2 + C sum hinge)/n, leaving b unpenalized."""
    scores = X @ w + b
    active = y * scores < 1
    n = len(y)
    loss = (0.5 * (w @ w) + C * hinge_loss(y, scores).sum()) / n
    dw = (w - C * (X[active].T @ y[active])) / n
    db = -C * y[active].sum() / n
    return loss, dw, db


def matrix(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not X.size or not np.isfinite(X).all():
        raise ValueError("Expected finite nonempty 2D features")
    return X


class LinearSVMScratch:
    def __init__(self, C=1., learning_rate=0.5, epochs=1500):
        self.C, self.learning_rate, self.epochs = C, learning_rate, epochs

    def fit(self, X, y):
        X, y = matrix(X), np.asarray(y)
        if y.shape != (len(X),) or y.dtype.kind not in "biufUS":
            raise ValueError("Expected one numeric or string label per row")
        if y.dtype.kind == "f" and not np.isfinite(y).all():
            raise ValueError("Nonfinite label")
        labels, indices = np.unique(y, return_inverse=True)
        if len(labels) != 2:
            raise ValueError("Exactly two classes required")
        if type(self.epochs) is not int or self.epochs < 1:
            raise ValueError("epochs must be a positive integer")
        for value in (self.C, self.learning_rate):
            if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                raise ValueError("C and learning rate must be finite and positive")
        signed = 2. * indices - 1
        w, b = np.zeros(X.shape[1]), 0.
        best, history = np.inf, []
        for step in range(1, self.epochs + 1):
            loss, dw, db = objective_gradient(X, signed, w, b, self.C)
            if not np.isfinite(loss):
                raise FloatingPointError("Scale features or reduce step size")
            history.append(float(loss))
            if loss < best:
                best, best_w, best_b = loss, w.copy(), b
            # Smaller late steps reduce oscillation at the hinge kink.
            rate = self.learning_rate / step ** 0.75
            w -= rate * dw
            b -= rate * db
        self.classes_, self.w_, self.b_ = labels, best_w, best_b
        self.history_, self.objective_ = history, best
        # A primal solver has no dual coefficients. These are candidates only.
        self.margin_indices_ = np.flatnonzero(signed * self.decision_function(X) <= 1 + 1e-3)
        return self

    def decision_function(self, X):
        if not hasattr(self, "w_"):
            raise RuntimeError("Fit the classifier first")
        X = matrix(X)
        if X.shape[1] != len(self.w_):
            raise ValueError("Wrong feature count")
        return X @ self.w_ + self.b_

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[(scores >= 0).astype(int)]


if __name__ == "__main__":
    X = np.array([[-2, 0], [-1, 1], [-1, -1], [1, 1], [1, -1], [2, 0]])
    model = LinearSVMScratch().fit(X, ["A"] * 3 + ["B"] * 3)
    print("Weights, bias, objective", model.w_, model.b_, model.objective_)
    print("Margin candidates", model.margin_indices_, "predictions", model.predict(X))
