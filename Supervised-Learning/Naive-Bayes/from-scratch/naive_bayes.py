"""Dense, single-output Naive Bayes classifiers. Only NumPy is required."""
import numpy as np


def matrix(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not X.size or not np.isfinite(X).all():
        raise ValueError("Expected a nonempty finite feature matrix")
    return X


class _NB:
    def fit(self, X, y):
        X, y = matrix(X), np.asarray(y)
        if y.shape != (len(X),) or y.dtype.kind not in "biufUS":
            raise ValueError("Expected one numeric or string target per row")
        if y.dtype.kind == "f" and not np.isfinite(y).all():
            raise ValueError("Nonfinite label")
        labels, counts = np.unique(y, return_counts=True)
        groups = [X[y == label] for label in labels]
        self._estimate(X, groups)
        self.classes_, self.class_count_ = labels, counts
        self.class_log_prior_ = np.log(counts / len(y))
        self.n_features_in_ = X.shape[1]
        return self

    def predict_log_proba(self, X):
        if not hasattr(self, "classes_"):
            raise RuntimeError("Fit before predicting")
        X = matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Wrong feature count")
        scores = self._log_likelihood(X) + self.class_log_prior_
        shifted = scores - scores.max(axis=1, keepdims=True)
        return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        scores = self.predict_log_proba(X)
        return self.classes_[scores.argmax(axis=1)]


class GaussianNB(_NB):
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def _estimate(self, X, groups):
        if not np.isfinite(self.var_smoothing) or self.var_smoothing <= 0:
            raise ValueError("Use positive variance smoothing")
        # A positive fallback also handles a completely constant dataset.
        scale = X.var(axis=0).max()
        self.epsilon_ = self.var_smoothing * (scale if scale > 0 else 1.)
        self.theta_ = np.array([g.mean(axis=0) for g in groups])
        self.var_ = np.array([g.var(axis=0) for g in groups]) + self.epsilon_

    def _log_likelihood(self, X):
        return np.column_stack([
            -0.5 * (np.log(2 * np.pi * var) + (X - mean)**2 / var).sum(axis=1)
            for mean, var in zip(self.theta_, self.var_)
        ])


class MultinomialNB(_NB):
    def __init__(self, alpha=1.):
        self.alpha = alpha

    def _check(self, X):
        if (X < 0).any():
            raise ValueError("Counts must be nonnegative")

    def _estimate(self, X, groups):
        self._check(X)
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("Use positive alpha")
        self.feature_count_ = np.array([g.sum(axis=0) for g in groups])
        smoothed = self.feature_count_ + self.alpha
        self.feature_log_prob_ = np.log(smoothed) - np.log(smoothed.sum(axis=1, keepdims=True))

    def _log_likelihood(self, X):
        self._check(X)
        return X @ self.feature_log_prob_.T


class BernoulliNB(MultinomialNB):
    def _check(self, X):
        if not np.isin(X, [0, 1]).all():
            raise ValueError("Binarize the features first")

    def _estimate(self, X, groups):
        self._check(X)
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("Use positive alpha")
        self.feature_count_ = np.array([g.sum(axis=0) for g in groups])
        n = np.array([len(g) for g in groups])[:, None]
        denominator = np.log(n + 2 * self.alpha)
        self.feature_log_prob_ = np.log(self.feature_count_ + self.alpha) - denominator
        self.absent_log_prob_ = np.log(n - self.feature_count_ + self.alpha) - denominator

    def _log_likelihood(self, X):
        self._check(X)
        return X @ self.feature_log_prob_.T + (1 - X) @ self.absent_log_prob_.T


if __name__ == "__main__":
    X = np.array([[2, 0], [1, 0], [0, 1], [0, 2]])
    y = ["spam", "spam", "ham", "ham"]
    for model in [GaussianNB(), MultinomialNB(), BernoulliNB()]:
        features = (X > 0).astype(int) if isinstance(model, BernoulliNB) else X
        model.fit(features, y)
        print(type(model).__name__, model.classes_, model.predict_proba([[1, 0]]))
