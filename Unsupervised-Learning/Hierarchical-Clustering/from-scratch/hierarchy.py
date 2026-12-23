"""Small, transparent agglomerative trees using only NumPy."""
from itertools import combinations

import numpy as np


def sample():
    return np.array([[0.], [2.], [7.], [10.]])


def distances(x, metric="euclidean"):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or len(x) < 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Provide at least two finite feature rows")
    delta = np.abs(x[:, None] - x[None, :])
    if metric == "manhattan":
        return delta.sum(axis=2)
    if metric == "euclidean":
        return np.linalg.norm(delta, axis=2)
    raise ValueError("Unknown metric")


def linkage(x, method="average", metric="euclidean"):
    """Output rows are left ID, right ID, height and merged size."""
    if method not in ("single", "complete", "average", "centroid", "ward"):
        raise ValueError("Unknown linkage")
    if method in ("centroid", "ward") and metric != "euclidean":
        raise ValueError("Centroid and Ward need Euclidean geometry")
    x = np.asarray(x, dtype=float)
    matrix = distances(x, metric)
    n = len(x)
    active = {i: (1, row) for i, row in enumerate(x)}
    d = {(i, j): matrix[i, j] for i, j in combinations(active, 2)}
    merges = []
    while len(active) > 1:
        # Resolve equal distances by ascending node IDs.
        a, b = min(d, key=lambda pair: (d[pair], pair))
        na, ca = active.pop(a)
        nb, cb = active.pop(b)
        count = na + nb
        mean = (na*ca + nb*cb) / count
        new = n + len(merges)
        merges.append([a, b, d.pop((a, b)), count])
        for c, (nc, cc) in active.items():
            da = d.pop(tuple(sorted((a, c))))
            db = d.pop(tuple(sorted((b, c))))
            if method == "single":
                value = min(da, db)
            elif method == "complete":
                value = max(da, db)
            elif method == "average":
                value = (na*da + nb*db) / count
            else:
                value = np.linalg.norm(mean-cc)
                if method == "ward":
                    value *= np.sqrt(2*count*nc/(count+nc))
            d[c, new] = value
        active[new] = count, mean
    return np.array(merges, dtype=float)


def cut(z, *, k=None, height=None):
    """Replay a prefix of a complete tree. Height includes merges at equality."""
    z = np.asarray(z, float)
    if z.ndim != 2 or z.shape[1] != 4 or not len(z) or not np.isfinite(z).all():
        raise ValueError("Expected a finite, four-column linkage matrix")
    n = len(z)+1
    if (k is None) == (height is None):
        raise ValueError("Choose either k or height")
    if height is not None:
        if not np.isfinite(height) or (np.diff(z[:, 2]) < 0).any():
            raise ValueError("Use a finite height and monotone tree, or choose k")
        k = n - int(np.sum(z[:, 2] <= height))
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= n:
        raise ValueError("k must be between one and n")
    groups = {i: [i] for i in range(n)}
    for i, (a, b, _, _) in enumerate(z[:n-k]):
        groups[n+i] = groups.pop(int(a)) + groups.pop(int(b))
    labels = np.empty(n, dtype=int)
    for label, members in enumerate(sorted(groups.values(), key=min)):
        labels[members] = label
    return labels


if __name__ == "__main__":
    print(distances(sample()))
    tree = linkage(sample())
    print(tree)
    print(cut(tree, height=4))
