"""Compare orderings, reuse the graph for extraction and check sensitivity."""
import sys
from pathlib import Path

import numpy as np
from sklearn import metrics
from sklearn.cluster import (OPTICS, DBSCAN, HDBSCAN, KMeans, AgglomerativeClustering,
                             cluster_optics_dbscan, cluster_optics_xi)
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT/"from-scratch"), str(ROOT/"production")])
from ordering import Ordering, sample
from segments import mall, save


def generate():
    rng = np.random.default_rng(42)
    centers = [(-.6, 0), (.6, 0), (4., 1.)]
    x = np.vstack([rng.normal(c, s, (80, 2)) for c, s in zip(centers, [.14, .14, .85])])
    return x, np.repeat([0, 1, 2], 80)


def evaluate(x, labels, truth=None):
    keep = labels >= 0
    k = len(set(labels[keep]))
    scores = dict(groups=k, noise=int(sum(~keep)), coverage=float(keep.mean()),
                  silhouette=None, db=None, ch=None)
    if 1 < k < keep.sum():
        a, b = x[keep], labels[keep]
        scores.update(silhouette=metrics.silhouette_score(a,b),
                      db=metrics.davies_bouldin_score(a,b),
                      ch=metrics.calinski_harabasz_score(a,b))
    if truth is not None:
        scores.update(ari=metrics.adjusted_rand_score(truth, labels),
                      nmi=metrics.normalized_mutual_info_score(truth, labels),
                      homogeneity=metrics.homogeneity_score(truth, labels),
                      completeness=metrics.completeness_score(truth, labels))
    return scores


def graph(model):
    return dict(ordering=model.ordering_, reachability=model.reachability_,
                core_distances=model.core_distances_)


def xi_cut(model, xi, size):
    return cluster_optics_xi(ordering=model.ordering_, reachability=model.reachability_,
                             predecessor=model.predecessor_, min_samples=model.min_samples,
                             xi=xi, min_cluster_size=size)


def sweep(x):
    results = []
    for m in [5, 8, 12]:
        for cap in [.5, np.inf]:
            model = OPTICS(min_samples=m, max_eps=cap, min_cluster_size=15).fit(x)
            for xi in [.03, .05, .1]:
                for size in [10, 15, 25]:
                    labels, intervals = xi_cut(model, xi, size)
                    results.append(dict(min_samples=m, max_eps=cap if np.isfinite(cap) else "inf",
                                        xi=xi, size=size, intervals=len(intervals), **evaluate(x, labels)))
    return results


def compare():
    x, y = generate()
    models = {"Xi": OPTICS(min_samples=8, min_cluster_size=40, xi=.05),
              "DBSCAN small": DBSCAN(eps=.2, min_samples=8),
              "DBSCAN large": DBSCAN(eps=.8, min_samples=8),
              "HDBSCAN": HDBSCAN(min_cluster_size=40, min_samples=8),
              "KMeans": KMeans(3, n_init=10, random_state=42),
              "Ward": AgglomerativeClustering(3)}
    results = {name:evaluate(x, model.fit_predict(x), y) for name, model in models.items()}
    for eps in [.2, .8]:
        labels = cluster_optics_dbscan(**graph(models["Xi"]), eps=eps)
        results[f"cut {eps}"] = evaluate(x, labels, y)
    return results


def reference():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(50, 3))
    result = []
    for data, m, cap in [(sample(), 3, 5.), (x, 5, 2.)]:
        manual = Ordering(m, cap).fit(data)
        sk = OPTICS(min_samples=m, max_eps=cap, cluster_method="dbscan", eps=cap).fit(data)
        for name in ("core_distances_", "reachability_"):
            np.testing.assert_allclose(getattr(manual, name), getattr(sk, name), atol=1e-10)
        np.testing.assert_array_equal(manual.ordering_, sk.ordering_)
        np.testing.assert_array_equal(manual.extract(cap), sk.labels_)
        result.append(dict(rows=len(data), matching_order=True,
                           ari=metrics.adjusted_rand_score(sk.labels_, manual.extract(cap))))
    return result


def scales():
    raw = mall()
    wide = np.c_[StandardScaler().fit_transform(raw),
                 np.random.default_rng(42).normal(0, .25, (len(raw), 20))]
    inputs = {type(s).__name__:s.fit_transform(raw)
              for s in [StandardScaler(), MinMaxScaler(), RobustScaler()]}
    inputs.update(wide=wide, pca=PCA(2).fit_transform(wide))
    return {name:evaluate(x, OPTICS(min_samples=8, min_cluster_size=15).fit_predict(x))
            for name, x in inputs.items()}


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        save("experiments.json", dict(reference=reference(), comparison=compare(),
                                      preprocessing=scales(), sweep=sweep(StandardScaler().fit_transform(mall()))))
