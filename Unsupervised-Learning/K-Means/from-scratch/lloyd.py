"""Dense Euclidean K-Means using only NumPy. Keep the winning run's history."""
import numpy as np


def squared(x, centers):
    return ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)


def seed(x, k, method, rng):
    if method == "random":
        return x[rng.choice(len(x), k, replace=False)].copy()
    chosen = [x[rng.integers(len(x))]]
    while len(chosen) < k:
        d2 = squared(x, np.array(chosen)).min(axis=1)
        chosen.append(x[rng.choice(len(x), p=d2/d2.sum())])
    return np.array(chosen)


def update(x, labels, distances, k):
    # Move difficult rows from clusters that can spare a member.
    labels = labels.copy()
    counts = np.bincount(labels, minlength=k)
    for empty in np.flatnonzero(counts == 0):
        donor = np.argmax(np.where(counts[labels] > 1, distances, -np.inf))
        counts[labels[donor]] -= 1
        labels[donor] = empty
        counts[empty] = 1
    return np.array([x[labels == j].mean(axis=0) for j in range(k)])


class Lloyd:
    def __init__(self, k=3, init="k-means++", n_init=5, max_iter=100, tol=1e-6, random_state=42):
        if any(not isinstance(v, int) or v < 1 for v in (k, n_init, max_iter)):
            raise ValueError("Use positive integer counts")
        if init not in ("random", "k-means++") or not np.isfinite(tol) or tol < 0:
            raise ValueError("Invalid initialization or tolerance")
        self.k, self.init, self.n_init = k, init, n_init
        self.max_iter, self.tol, self.random_state = max_iter, tol, random_state

    @staticmethod
    def matrix(x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or not x.size or not np.isfinite(x).all():
            raise ValueError("Expected a finite nonempty matrix")
        return x

    def fit(self, x):
        x = self.matrix(x)
        if len(np.unique(x, axis=0)) < self.k:
            raise ValueError("Need at least k distinct samples")
        rng = np.random.default_rng(self.random_state)
        best = np.inf
        self.costs_ = []
        for _ in range(self.n_init):
            centers = seed(x, self.k, self.init, rng)
            history = [centers.copy()]
            for _ in range(self.max_iter):
                d2 = squared(x, centers)
                new = update(x, d2.argmin(axis=1), d2.min(axis=1), self.k)
                shift = np.linalg.norm(new-centers, axis=1).max()
                centers = new
                history.append(new.copy())
                if shift <= self.tol:
                    break
            d2 = squared(x, centers)
            cost = float(d2.min(axis=1).sum())
            self.costs_.append(cost)
            if cost < best:
                best = self.inertia_ = cost
                self.cluster_centers_, self.labels_ = centers, d2.argmin(axis=1)
                self.history_, self.n_iter_ = history, len(history)-1
        return self

    def predict(self, x):
        x = self.matrix(x)
        if not hasattr(self, "cluster_centers_") or x.shape[1] != self.cluster_centers_.shape[1]:
            raise ValueError("Fit first and supply the training features")
        return squared(x, self.cluster_centers_).argmin(axis=1)

    def fit_predict(self, x):
        return self.fit(x).labels_


def sample():
    rng = np.random.default_rng(42)
    return np.vstack([rng.normal(m, .8, (50, 2)) for m in [(0,0), (5,1), (2,5)]])


if __name__ == "__main__":
    model = Lloyd().fit(sample())
    print(model.cluster_centers_.round(3), model.inertia_, model.n_iter_)
