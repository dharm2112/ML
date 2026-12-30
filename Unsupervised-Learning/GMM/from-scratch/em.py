"""Full-covariance EM in NumPy. Rows are observations."""
import numpy as np


def gaussian(x, mean, variance):
    if variance <= 0:
        raise ValueError("Variance must be positive")
    return np.exp(-.5 * (np.asarray(x) - mean)**2 / variance) / np.sqrt(2*np.pi*variance)


def log_pdf(x, mean, covariance):
    factor = np.linalg.cholesky(covariance)
    z = np.linalg.solve(factor, (x - mean).T)
    return -.5 * (x.shape[1]*np.log(2*np.pi) + (z*z).sum(axis=0)) - np.log(factor.diagonal()).sum()


def expectation(x, weights, means, covariances):
    joint = np.column_stack([np.log(w) + log_pdf(x, m, c)
                             for w, m, c in zip(weights, means, covariances)])
    log_density = np.logaddexp.reduce(joint, axis=1)
    return np.exp(joint - log_density[:, None]), log_density


def maximize(x, responsibilities, reg=1e-6):
    counts = responsibilities.sum(axis=0)
    if counts.min() < 1e-10:
        raise ValueError("Empty component. Restart with different means or fewer components.")
    means = responsibilities.T @ x / counts[:, None]
    covariances = []
    for mean, r, count in zip(means, responsibilities.T, counts):
        delta = x - mean
        covariances.append((delta.T * r) @ delta / count + reg*np.eye(x.shape[1]))
    return counts / len(x), means, np.array(covariances)


class Mixture:
    def __init__(self, k, seed=42, reg=1e-6, tol=1e-7, steps=300):
        self.k, self.seed, self.reg, self.tol, self.steps = k, seed, reg, tol, steps

    def fit(self, x, means=None, covariances=None):
        x = np.asarray(x, dtype=float)
        if (x.ndim != 2 or not np.isfinite(x).all() or not 1 <= self.k <= len(x)
                or self.reg < 0 or self.steps < 1 or self.tol < 0):
            raise ValueError("Check finite 2D inputs, component count and EM settings")
        if means is None:
            means = x[np.random.default_rng(self.seed).choice(len(x), self.k, replace=False)]
        if covariances is None:
            centered = x - x.mean(axis=0)
            base = centered.T @ centered / len(x) + self.reg*np.eye(x.shape[1])
            covariances = np.repeat(base[None], self.k, axis=0)
        if np.shape(means) != (self.k, x.shape[1]) or np.shape(covariances) != (self.k, x.shape[1], x.shape[1]):
            raise ValueError("Initial parameters must match component and feature counts")
        self.params = (np.ones(self.k)/self.k, np.asarray(means), np.asarray(covariances))
        r, scores = expectation(x, *self.params)
        self.history = [scores.mean()]
        self.converged = False
        for _ in range(self.steps):
            self.params = maximize(x, r, self.reg)
            r, scores = expectation(x, *self.params)
            self.history.append(scores.mean())
            if abs(self.history[-1] - self.history[-2]) <= self.tol:
                self.converged = True
                break
        self.weights, self.means, self.covariances = self.params
        return self

    def predict_proba(self, x):
        return expectation(np.asarray(x), *self.params)[0]

    def predict(self, x):
        return self.predict_proba(x).argmax(axis=1)

    def score_samples(self, x):
        return expectation(np.asarray(x), *self.params)[1]


LINE = np.array([-2., -1., 1., 2.])[:, None]
START = (np.array([.5, .5]), np.array([[-1.], [1.]]), np.ones((2, 1, 1)))


def clouds():
    rng = np.random.default_rng(42)
    x = np.vstack([rng.multivariate_normal(m, c, 200) for m, c in [
        ([-2, 0], [[1.3, .94], [.94, 1]]), ([2, 0], [[1, -.8], [-.8, 1]]),
        ([0, 3], [[1.3, 0], [0, .3]])]])
    return x, np.repeat(np.arange(3), 200)


if __name__ == "__main__":
    params = START
    for i in range(10):
        r, scores = expectation(LINE, *params)
        print(i, params[1][0, 0], params[2][0, 0, 0], scores.sum(), r[:, 0])
        params = maximize(LINE, r, 0)
    model = Mixture(3).fit(clouds()[0])
    print("Weights", model.weights, "Converged", model.converged)
