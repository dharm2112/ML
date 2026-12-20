"""Small numerical checks for sampling, bundling and histogram subtraction."""
import numpy as np


def bundle(x):
    if (x.sum(axis=1) > 1).any() or not np.isin(x, [0, 1]).all():
        raise ValueError("Expected mutually exclusive binary indicators")
    return x @ np.arange(1, x.shape[1] + 1)


def sample(g, top, other, seed=42):
    order = np.argsort(-np.abs(g))
    if not 0 < top < len(g) or not 0 < other <= len(g) - top:
        raise ValueError("Invalid sample counts")
    chosen = np.random.default_rng(seed).choice(order[top:], other, replace=False)
    return np.r_[order[:top], chosen], np.r_[np.ones(top), np.full(other, (len(g)-top)/other)]


if __name__ == "__main__":
    g = np.array([4, 2, -2, -4])
    bins = np.array([0, 0, 1, 1])
    parent = np.bincount(bins, weights=g)
    left = np.bincount(bins[:2], weights=g[:2], minlength=2)
    print("Parent, left, right", parent, left, parent - left)
    print("Rows and factors", sample(np.arange(10), 2, 2))
    print("Bundle", bundle(np.array([[1, 0], [0, 1], [0, 0]])))
