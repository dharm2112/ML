"""Unweighted DBSCAN with on-demand NumPy neighborhoods and optional snapshots."""
from collections import deque
import numpy as np

UNSEEN, NOISE = -2, -1


def sample():
    return np.array([0, 1, 2, 3, 7, 8, 9, 13], dtype=float)[:, None]


def shared():
    return np.array([-1.8, -1.7, -1.6, -1., 0., 1., 1.6, 1.7, 1.8])[:, None]


def distances(x, point, p=2):
    return np.linalg.norm(x - point, ord=p, axis=1)


class Density:
    def __init__(self, eps=1., min_samples=3, p=2, trace=False):
        if not np.isfinite(eps) or eps <= 0 or not np.isfinite(p) or p < 1:
            raise ValueError("Use finite eps > 0 and p >= 1")
        if not isinstance(min_samples, int) or min_samples < 1:
            raise ValueError("Use a positive integer min_samples")
        self.eps, self.min_samples, self.p, self.trace = eps, min_samples, p, trace

    def neighbors(self, i):
        return np.flatnonzero(distances(self.x_, self.x_[i], self.p) <= self.eps)

    def visit(self, i):
        self.visited_[i] = True
        near = self.neighbors(i)
        self.core_[i] = len(near) >= self.min_samples
        return near

    def record(self, i):
        if self.trace:
            self.history_.append((int(i), self.labels_.copy(), self.core_.copy()))

    def expand(self, start, near, group):
        self.labels_[start] = group
        self.record(start)
        queue = deque(near)
        queued = set(near)
        while queue:
            i = queue.popleft()
            if self.labels_[i] >= 0:
                continue
            if not self.visited_[i]:
                adjacent = self.visit(i)
                if self.core_[i]:
                    for j in adjacent:
                        if j not in queued:
                            queued.add(j)
                            queue.append(j)
            # A previously visited noise point can become a border point.
            self.labels_[i] = group
            self.record(i)

    def fit(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or not x.size or not np.isfinite(x).all():
            raise ValueError("Supply a nonempty finite 2D array")
        self.x_ = x.copy()
        self.labels_ = np.full(len(x), UNSEEN)
        self.visited_ = np.zeros(len(x), dtype=bool)
        self.core_ = np.zeros(len(x), dtype=bool)
        self.history_ = []
        group = 0
        for i in range(len(x)):
            if self.visited_[i]:
                continue
            near = self.visit(i)
            if self.core_[i]:
                self.expand(i, near, group)
                group += 1
            else:
                self.labels_[i] = NOISE
                self.record(i)
        self.core_sample_indices_ = np.flatnonzero(self.core_)
        self.components_ = self.x_[self.core_]
        self.border_ = (~self.core_) & (self.labels_ >= 0)
        self.noise_ = self.labels_ == NOISE
        return self

    def fit_predict(self, x):
        return self.fit(x).labels_


if __name__ == "__main__":
    model = Density(trace=True).fit(sample())
    for i, labels, _ in model.history_:
        print("Visited or assigned", i, labels)
    print("Core indices", model.core_sample_indices_)
    print("Border indices", np.flatnonzero(model.border_))
    print("Noise indices", np.flatnonzero(model.noise_))
