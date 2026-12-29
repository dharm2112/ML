"""Small, exact Euclidean HDBSCAN* demonstration for distinct rows."""
import numpy as np


def distances(x, k):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not 1 <= k < len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite matrix and 1 <= k < n")
    d = np.linalg.norm(x[:, None] - x[None, :], axis=2)
    if np.any(d[np.triu_indices(len(x), 1)] == 0):
        raise ValueError("This demo requires distinct points")
    core = np.partition(d, k, axis=1)[:, k]
    reach = np.maximum(d, np.maximum.outer(core, core))
    np.fill_diagonal(reach, 0)
    return d, core, reach


def prim(weights):
    n = len(weights)
    parent = np.zeros(n, dtype=int)
    cost = weights[0].copy()
    used = np.zeros(n, dtype=bool)
    used[0] = True
    edges = []
    for _ in range(n - 1):
        v = np.argmin(np.where(used, np.inf, cost))
        edges.append((float(cost[v]), int(parent[v]), int(v)))
        used[v] = True
        better = weights[v] < cost
        parent[better] = v
        cost[better] = weights[v, better]
    return sorted(edges)


def hierarchy(edges):
    # Each merge creates a node with the next available integer ID.
    n = len(edges) + 1
    owner = np.arange(n)
    members = {i: [i] for i in range(n)}
    splits = {}
    for node, (weight, u, v) in enumerate(edges, n):
        a, b = owner[u], owner[v]
        members[node] = members[a] + members[b]
        owner[members[node]] = node
        splits[node] = (a, b, 1 / weight)
    return members, splits


def condense(members, splits, size):
    branches = {}

    def visit(node, birth):
        branch = branches[node] = dict(birth=birth, exits={}, children=[])
        while True:
            a, b, level = splits[node]
            keep = [i for i in (a, b) if len(members[i]) >= size]
            for i in (a, b):
                if len(keep) == 2 or i not in keep:
                    branch["exits"].update(dict.fromkeys(members[i], level))
            if len(keep) != 1:
                branch["children"] = keep
                for child in keep:
                    visit(child, level)
                break
            node = keep[0]  # One survivor continues under the old identity.
        branch["stability"] = sum(t - birth for t in branch["exits"].values())

    visit(max(splits), 0)
    return branches


def fit(x, size=3, k=1, method="eom"):
    if not 2 <= size <= len(x) or method not in ("eom", "leaf"):
        raise ValueError("Check cluster size or method")
    d, core, reach = distances(x, k)
    edges = prim(reach)
    members, splits = hierarchy(edges)
    tree = condense(members, splits, size)

    def select(node):
        below = [i for child in tree[node]["children"] for i in select(child)]
        if node == max(splits):
            return below
        total = sum(tree[i]["stability"] for i in below)
        if not below or (method == "eom" and tree[node]["stability"] >= total):
            return [node]
        return below

    labels = np.full(len(x), -1)
    for label, node in enumerate(select(max(splits))):
        labels[members[node]] = label
    return labels, tree, edges


LINE = np.array([0, 1, 3, 13, 15, 16, 40])[:, None]
if __name__ == "__main__":
    print("Core distances", distances(LINE, 1)[1])
    labels, tree, edges = fit(LINE)
    print("Edges", edges, "Branches", tree, "Labels", labels)
    from sklearn.datasets import make_blobs
    import matplotlib.pyplot as plt
    from pathlib import Path

    x, _ = make_blobs(120, centers=3, cluster_std=[.25, .7, 1.6], random_state=42)
    labels, _, _ = fit(x, 8, 4)
    plt.scatter(*x.T, c=labels, cmap="viridis")
    plt.title("NumPy extraction on three simulated populations")
    folder = Path(__file__).resolve().parents[1] / "outputs/visualizations"
    folder.mkdir(parents=True, exist_ok=True)
    plt.savefig(folder / "scratch.png")
