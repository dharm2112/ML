import hdbscan
import numpy as np
import pytest
from scipy.spatial.distance import cdist, squareform
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.cluster.hierarchy import linkage
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from density import LINE, distances, fit, hierarchy, prim


def test_graph():
    x = np.random.default_rng(12).normal(size=(25, 2))
    d, core, reach = distances(x, 4)
    np.testing.assert_allclose(d, cdist(x, x))
    knn = NearestNeighbors(n_neighbors=4).fit(x)
    np.testing.assert_allclose(core, knn.kneighbors()[0][:, -1])
    reference = hdbscan.HDBSCAN(min_samples=4, min_cluster_size=4, algorithm="generic",
                                gen_min_span_tree=True).fit(x)
    edges = prim(reach)
    weights = [w for w, _, _ in edges]
    np.testing.assert_allclose(weights, np.sort(reference.minimum_spanning_tree_.to_numpy()[:, 2]))
    np.testing.assert_allclose(sum(weights), minimum_spanning_tree(reach).sum())
    _, splits = hierarchy(edges)
    np.testing.assert_allclose([1 / t for _, _, t in splits.values()],
                               linkage(squareform(reach), method="single")[:, 2])


def test_condensation():
    labels, tree, _ = fit(LINE)
    assert labels.tolist() == [0, 0, 0, 1, 1, 1, -1]
    ref = hdbscan.HDBSCAN(min_samples=1, min_cluster_size=3).fit(LINE)
    rows = ref.condensed_tree_.to_numpy()
    for branch in tree.values():
        exits = sorted(branch["exits"])
        ids = [i for i in set(rows["parent"])
               if sorted(rows["child"][(rows["parent"] == i) & (rows["child_size"] == 1)]) == exits]
        if branch["children"]:
            i = min(rows["parent"])
            birth = 0
        else:
            i, = ids
            birth = rows["lambda_val"][rows["child"] == i].item()
        group = rows[rows["parent"] == i]
        assert branch["birth"] == pytest.approx(birth)
        assert branch["stability"] == pytest.approx(
            sum((group["lambda_val"] - birth) * group["child_size"]))


@pytest.mark.parametrize("method", ["leaf", "eom"])
def test_selection(method):
    x, _ = make_blobs(120, centers=3, cluster_std=[.25, .7, 1.6], random_state=42)
    labels, _, _ = fit(x, 8, 4, method)
    ref = hdbscan.HDBSCAN(min_samples=4, min_cluster_size=8, algorithm="generic",
                          cluster_selection_method=method).fit_predict(x)
    assert adjusted_rand_score(labels, ref) == 1
    np.testing.assert_array_equal(labels == -1, ref == -1)


def test_limits():
    with pytest.raises(ValueError):
        fit([[0], [0], [1]])
    assert all(fit(LINE, 5)[0] == -1)
