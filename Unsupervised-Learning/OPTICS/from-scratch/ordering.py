"""Educational OPTICS ordering and fixed-radius extraction with NumPy."""
from heapq import heappop, heappush

import numpy as np


def sample():
    return np.array([0., 10., 1., 3., 12., 15., 30.])[:, None]


def distances(x, point, p=2):
    return np.linalg.norm(x-point, ord=p, axis=1)


class Ordering:
    def __init__(self, min_samples=3, max_eps=5., p=2):
        if not isinstance(min_samples, int) or min_samples < 2:
            raise ValueError("min_samples must be an integer >= 2")
        if not max_eps > 0 or not np.isfinite(p) or p < 1:
            raise ValueError("Use max_eps > 0 and finite p >= 1")
        self.min_samples, self.max_eps, self.p = min_samples, max_eps, p

    def fit(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or not x.size or not np.isfinite(x).all() or len(x) < self.min_samples:
            raise ValueError("Need a finite matrix with at least min_samples rows")
        n = len(x)
        self.core_distances_ = np.full(n, np.inf)
        self.reachability_ = np.full(n, np.inf)
        self.predecessor_ = np.full(n, -1, dtype=int)
        self.processed_ = np.zeros(n, dtype=bool)
        order = []
        for start in range(n):
            if self.processed_[start]:
                continue
            seeds = [(np.inf, start)]
            while seeds:
                key, i = heappop(seeds)
                # A better candidate may have replaced this heap entry.
                if self.processed_[i] or key > self.reachability_[i]:
                    continue
                self.processed_[i] = True
                order.append(i)
                d = distances(x, x[i], self.p)
                near = d <= self.max_eps
                if near.sum() < self.min_samples:
                    continue
                rank = self.min_samples-1
                core = np.partition(d[near], rank)[rank]
                self.core_distances_[i] = core
                for j in np.flatnonzero(near & ~self.processed_):
                    candidate = max(core, d[j])
                    if candidate < self.reachability_[j]:
                        self.reachability_[j] = candidate
                        self.predecessor_[j] = i
                        heappush(seeds, (candidate, int(j)))
        self.ordering_ = np.array(order)
        return self

    def extract(self, eps):
        if not hasattr(self, "ordering_"):
            raise ValueError("Fit first")
        if not np.isfinite(eps) or not 0 < eps <= self.max_eps:
            raise ValueError("Use a finite extraction radius in (0, max_eps]")
        labels = np.full(len(self.ordering_), -1, dtype=int)
        group = -1
        for i in self.ordering_:
            if self.reachability_[i] > eps:
                if self.core_distances_[i] > eps:
                    continue
                group += 1
            labels[i] = group
        return labels


if __name__ == "__main__":
    tree = Ordering().fit(sample())
    for i in tree.ordering_:
        print(i, sample()[i, 0], tree.core_distances_[i], tree.reachability_[i], tree.predecessor_[i])
    print("Labels in input order", tree.extract(5))
