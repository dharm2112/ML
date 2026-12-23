"""Compare entire trees and flat cuts. Run from the module root."""
import sys
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import cophenet, cut_tree, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import load_iris
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, normalized_mutual_info_score, silhouette_score)
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT / "production"), str(ROOT / "from-scratch")])
import hierarchy
from segments import mall, save

METHODS = ["single", "complete", "average", "centroid", "ward"]


def compare():
    x = np.random.default_rng(42).normal(size=(18, 3))
    results = {}
    for method in METHODS:
        manual = hierarchy.linkage(x, method)
        ref = linkage(x, method=method)
        np.testing.assert_allclose(manual, ref, atol=1e-10)
        labels = hierarchy.cut(manual, k=4)
        row = dict(scipy_ari=adjusted_rand_score(labels, cut_tree(ref, n_clusters=4).ravel()),
                   height_error=float(np.max(abs(manual[:, 2]-ref[:, 2]))))
        if method != "centroid":
            sk = AgglomerativeClustering(4, linkage=method, compute_distances=True).fit(x)
            np.testing.assert_allclose(sk.distances_, ref[:, 2])
            row["sklearn_ari"] = adjusted_rand_score(labels, sk.labels_)
        results[method] = row
    return results


def sweep():
    x = StandardScaler().fit_transform(mall())
    results = []
    for method in METHODS:
        for metric in (["euclidean"] if method in ("ward","centroid") else ["euclidean","cityblock"]):
            condensed = pdist(x, metric=metric)
            tree = linkage(condensed, method=method)
            corr = cophenet(tree, condensed)[0]
            for k in range(2, 10):
                labels = hierarchy.cut(tree, k=k)
                results.append(dict(method=method, metric=metric, k=k, cophenetic=float(corr),
                                    silhouette=silhouette_score(x, labels, metric=metric),
                                    db_euclidean=davies_bouldin_score(x, labels),
                                    ch_euclidean=calinski_harabasz_score(x, labels)))
    return results


def graph_demo():
    x, truth = load_iris(return_X_y=True)
    x = StandardScaler().fit_transform(x)
    graph = kneighbors_graph(x, 55, include_self=False)
    results = {}
    for name, edges in [("free", None), ("neighbors", graph)]:
        model = AgglomerativeClustering(3, connectivity=edges, compute_full_tree=True)
        labels = model.fit_predict(x)
        results[name] = dict(ari=adjusted_rand_score(truth, labels),
                             nmi=normalized_mutual_info_score(truth, labels))
    return results


def thresholds():
    x = hierarchy.sample()
    tree = linkage(x, method="average")
    results = []
    for h in [1., 2.5, 4., 8.]:
        model = AgglomerativeClustering(n_clusters=None, distance_threshold=h, linkage="average",
                                        metric="euclidean", compute_full_tree=True)
        labels = model.fit_predict(x)
        other = fcluster(tree, t=h, criterion="distance")
        assert adjusted_rand_score(labels, other) == 1.
        results.append(dict(height=h, groups=int(model.n_clusters_), labels=labels.tolist()))
    return results


if __name__ == "__main__":
    save("experiments.json", dict(reference=compare(), mall=sweep(), iris=graph_demo(),
                                  thresholds=thresholds()))
