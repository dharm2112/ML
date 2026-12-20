"""Small dense squared-loss booster. Rules map node IDs to splits or values."""
import numpy as np


def soft(g, l1):
    return np.sign(g) * np.maximum(np.abs(g) - l1, 0)


def histogram(bins, g, h, size):
    return np.column_stack([np.bincount(bins, weights=w, minlength=size)
                            for w in (g, h, np.ones(len(g)))])


class HistogramBoost:
    def __init__(self, rounds=3, leaves=3, bins=8, rate=.3, minimum=1, l1=0., l2=1., gamma=0.):
        if min(rounds, leaves, minimum) < 1 or bins < 2 or min(l1, l2, gamma) < 0 or rate <= 0:
            raise ValueError("Invalid tree settings")
        self.rounds, self.leaves, self.bins = rounds, leaves, bins
        self.rate, self.minimum, self.l1, self.l2, self.gamma = rate, minimum, l1, l2, gamma

    def encode(self, x):
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] != len(self.cuts) or not np.isfinite(x).all():
            raise ValueError("Expected finite matrix with training columns")
        return np.column_stack([np.searchsorted(c, x[:, j]) for j, c in enumerate(self.cuts)])

    def candidate(self, x, g, h, rows):
        def score(a, b):
            return soft(a, self.l1) ** 2 / (b + self.l2)

        best = (0., None)
        for j, cuts in enumerate(self.cuts):
            hist = histogram(x[rows, j], g[rows], h[rows], len(cuts) + 1)
            prefix = hist.cumsum(axis=0)
            G, H, n = prefix[-1]
            for k, (gl, hl, count) in enumerate(prefix[:-1]):
                if min(count, n - count) < self.minimum:
                    continue
                gain = .5 * (score(gl, hl) + score(G-gl, H-hl) - score(G, H)) - self.gamma
                if gain > best[0]:
                    best = gain, (j, k)
        return best

    def grow(self, x, g, h):
        tree, pending = {}, {}

        def add(node, rows):
            tree[node] = -soft(g[rows].sum(), self.l1) / (h[rows].sum() + self.l2)
            gain, rule = self.candidate(x, g, h, rows)
            if rule is not None:
                pending[node] = gain, rule, rows

        add(1, np.arange(len(x)))
        for _ in range(self.leaves - 1):
            if not pending:
                break
            node = max(pending, key=lambda i: pending[i][0])
            gain, (j, k), rows = pending.pop(node)
            self.trace.append((node, j, k, float(gain)))
            tree[node] = (j, k)
            left = x[rows, j] <= k
            add(node * 2, rows[left])
            add(node * 2 + 1, rows[~left])
        return tree

    @staticmethod
    def apply(tree, x):
        values = []
        for row in x:
            node = 1
            while isinstance(tree[node], tuple):
                j, k = tree[node]
                node = 2 * node + int(row[j] > k)
            values.append(tree[node])
        return np.array(values)

    def fit(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if (x.ndim != 2 or not x.size or y.shape != (len(x),)
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError("Expected finite training rows and one target per row")
        q = np.arange(1, self.bins) / self.bins
        self.cuts = [np.unique(np.quantile(col, q)) for col in x.T]
        b = self.encode(x)
        self.base = y.mean()
        p = np.full(len(y), self.base)
        self.trees, self.trace = [], []
        for _ in range(self.rounds):
            tree = self.grow(b, p - y, np.ones(len(y)))
            self.trees.append(tree)
            p += self.rate * self.apply(tree, b)
        return self

    def predict(self, x):
        b = self.encode(x)
        return self.base + self.rate * sum(self.apply(t, b) for t in self.trees)


if __name__ == "__main__":
    x = np.arange(1, 5)[:, None]
    model = HistogramBoost(rounds=1, bins=4, rate=.5).fit(x, [2, 4, 8, 10])
    print(model.trace, model.predict(x))
