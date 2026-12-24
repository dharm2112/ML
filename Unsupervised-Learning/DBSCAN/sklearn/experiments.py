"""Compare density, hierarchy, centroid and mixture models on two moons."""
import sys
from pathlib import Path

import numpy as np
from sklearn import metrics
from sklearn.cluster import AgglomerativeClustering, DBSCAN, HDBSCAN, KMeans, OPTICS
from sklearn.datasets import make_moons
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors, sort_graph_by_row_values
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT / "production"), str(ROOT / "from-scratch")])
from segments import mall, save
from density import Density, shared


def evaluate(x, labels, truth=None):
    keep = labels != -1
    k = len(np.unique(labels[keep]))
    result = dict(groups=k, noise=int((~keep).sum()), coverage=float(keep.mean()),
                  silhouette=None, db=None, ch=None)
    if 1 < k < keep.sum():
        data, groups = x[keep], labels[keep]
        result.update(silhouette=metrics.silhouette_score(data, groups),
                      db=metrics.davies_bouldin_score(data, groups),
                      ch=metrics.calinski_harabasz_score(data, groups))
    if truth is not None:
        # External scores include -1 as a separate predicted category.
        result.update(ari=metrics.adjusted_rand_score(truth, labels),
                      nmi=metrics.normalized_mutual_info_score(truth, labels),
                      homogeneity=metrics.homogeneity_score(truth, labels),
                      completeness=metrics.completeness_score(truth, labels))
    return result


def sweep():
    x = StandardScaler().fit_transform(mall())
    return [dict(eps=e, min_samples=m, **evaluate(x, DBSCAN(eps=e, min_samples=m).fit_predict(x)))
            for m in (3, 5, 8, 12) for e in (.1, .18, .25, .3, .32, .35, .38, .45, .6, 1.)]


def compare():
    x, truth = make_moons(300, noise=.045, random_state=42)
    models = [DBSCAN(eps=.18), KMeans(2, n_init=10, random_state=42),
              AgglomerativeClustering(2), GaussianMixture(2, random_state=42),
              OPTICS(min_samples=5, cluster_method="dbscan", eps=.18),
              HDBSCAN(min_cluster_size=15, min_samples=5)]
    report = {type(m).__name__: evaluate(x, m.fit_predict(x), truth) for m in models}
    manual = Density(.18, 5).fit(x)
    np.testing.assert_array_equal(manual.core_sample_indices_, models[0].core_sample_indices_)
    np.testing.assert_array_equal(manual.labels_, models[0].labels_)
    graph = NearestNeighbors(radius=.18).fit(x).radius_neighbors_graph(x, mode="distance")
    graph = sort_graph_by_row_values(graph, warn_when_not_sorted=False)
    sparse = DBSCAN(eps=.18, metric="precomputed").fit_predict(graph)
    np.testing.assert_array_equal(sparse, manual.labels_)
    return report


def preprocessing():
    raw = mall()
    result = {}
    for scaler in (StandardScaler(), MinMaxScaler(), RobustScaler()):
        x = scaler.fit_transform(raw)
        result[type(scaler).__name__] = evaluate(x, DBSCAN(eps=.35).fit_predict(x))
    # Add irrelevant dimensions, then compare a two-component projection.
    wide = np.column_stack([StandardScaler().fit_transform(raw),
                            np.random.default_rng(42).normal(0, .25, (len(raw), 20))])
    for name, x in [("wide", wide), ("pca", PCA(2).fit_transform(wide))]:
        result[name] = evaluate(x, DBSCAN(eps=.35).fit_predict(x))
    return result


def ambiguity():
    x = shared()
    left = Density(1, 4).fit_predict(x)
    right = Density(1, 4).fit_predict(x[::-1])[::-1]
    return dict(left_first=left.tolist(), right_first=right.tolist(),
                joins_left=[bool(y[4] == y[0]) for y in (left, right)])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        save("experiments.json", dict(moons=compare(), mall=sweep(),
                                      preprocessing=preprocessing(), border=ambiguity()))
