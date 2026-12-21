"""Teaching approximation. Prefix features plus ordinary squared-loss boosting."""
import numpy as np


def encode(keys, y, prior=.5, strength=1.):
    if strength <= 0 or len(keys) != len(y):
        raise ValueError("Use positive smoothing and one target per key")
    sums, counts, values = {}, {}, []
    for k, target in zip(keys, y):
        s, n = sums.get(k, 0.), counts.get(k, 0)
        values.append((s + strength*prior) / (n + strength))
        sums[k], counts[k] = s + target, n + 1
    lookup = {k: (sums[k] + strength*prior)/(counts[k] + strength) for k in sums}
    return np.array(values), lookup


def route(x, rules):
    leaf = np.zeros(len(x), dtype=int)
    for j, cut in rules:
        leaf = 2*leaf + (x[:, j] > cut)
    return leaf


def tree(x, residual, depth, l2):
    # The same test is shared across every node on a given level.
    rules = []
    best_loss = residual @ residual
    values = np.zeros(1)
    for level in range(depth):
        best = None
        for j, col in enumerate(x.T):
            u = np.unique(col)
            for cut in (u[1:] + u[:-1])/2:
                trial = rules + [(j, float(cut))]
                ids = route(x, trial)
                n = np.bincount(ids, minlength=2**(level+1))
                totals = np.bincount(ids, weights=residual, minlength=len(n))
                w = np.divide(totals, n+l2, out=np.zeros_like(totals), where=n>0)
                loss = ((residual-w[ids])**2).sum() + l2*(w @ w)
                if loss < best_loss - 1e-12:
                    best_loss, best = loss, (trial, w)
        if best is None:
            break
        rules, values = best
    return rules, values


class TinyBoost:
    def __init__(self, rounds=5, depth=2, rate=.3, l2=1.):
        if rounds < 1 or not 1 <= depth <= 8 or l2 < 0 or not 0 < rate <= 1:
            raise ValueError("Invalid tree settings")
        self.rounds, self.depth, self.rate, self.l2 = rounds, depth, rate, l2

    def fit(self, age, city, y):
        y = np.asarray(y, float)
        if y.shape != (len(age),) or not len(y) or not np.isfinite(y).all():
            raise ValueError("One finite target per row required")
        ctr, self.lookup = encode(city, y)
        x = np.column_stack([age, ctr]).astype(float)
        if not np.isfinite(x).all():
            raise ValueError("Use finite numeric inputs")
        self.base, self.trees = y.mean(), []
        pred = np.full(len(y), self.base)
        for _ in range(self.rounds):
            rules, values = tree(x, y-pred, self.depth, self.l2)
            self.trees.append((rules, values))
            pred += self.rate * values[route(x, rules)]
        return self

    def predict(self, age, city):
        x = np.column_stack([age, [self.lookup.get(k, .5) for k in city]]).astype(float)
        if not np.isfinite(x).all():
            raise ValueError("Use finite numeric inputs")
        return self.base + self.rate*sum(v[route(x, r)] for r, v in self.trees)


if __name__ == "__main__":
    cities = ["Ahmedabad", "Surat", "Ahmedabad", "Ahmedabad"]
    labels = [1, 0, 0, 1]
    print("Prefix and final values", encode(cities, labels))
    model = TinyBoost().fit([21, 22, 20, 23], cities, labels)
    print("First tree", model.trees[0])
    print("Scores", model.predict([20, 22], ["Ahmedabad", "Vadodara"]))
