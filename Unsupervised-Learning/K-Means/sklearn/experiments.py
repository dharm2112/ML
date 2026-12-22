"""Reproducible comparisons and a small parameter sweep."""
import sys
from pathlib import Path

import numpy as np
from sklearn import metrics
from sklearn.cluster import (AgglomerativeClustering, BisectingKMeans, DBSCAN,
                             KMeans, MeanShift, MiniBatchKMeans, OPTICS)
from sklearn.datasets import load_iris, make_moons
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT / "production"), str(ROOT / "from-scratch")])
from segments import mall, save
from lloyd import Lloyd, sample


def compare():
    x = sample()
    manual = Lloyd().fit(x)
    sk = KMeans(3, init=manual.history_[0], n_init=1, tol=0, random_state=42)
    distances = sk.fit_transform(x)
    np.testing.assert_allclose(distances, sk.transform(x))
    np.testing.assert_array_equal(sk.predict(x), sk.labels_)
    return dict(numpy=manual.inertia_, sklearn=sk.inertia_, iterations=sk.n_iter_,
                centers=sk.cluster_centers_.tolist(), first_distances=distances[0].tolist(),
                ari=metrics.adjusted_rand_score(manual.labels_, sk.labels_))


def sweep():
    x = StandardScaler().fit_transform(mall())
    runs = []
    for init in ["random", "k-means++"]:
        for starts in [1, 10]:
            for limit, tol in [(1, 0.), (100, 1e-4), (100, .1)]:
                for method in ["lloyd", "elkan"]:
                    model = KMeans(5, init=init, n_init=starts, max_iter=limit, tol=tol,
                                   algorithm=method, random_state=42, verbose=0).fit(x)
                    runs.append(dict(init=init, n_init=starts, limit=limit, tol=tol,
                                     method=method, cost=model.inertia_, steps=model.n_iter_))
    return runs


def iris():
    raw, truth = load_iris(return_X_y=True)
    records = {}
    for transform in [StandardScaler(), MinMaxScaler(), RobustScaler()]:
        x = transform.fit_transform(raw)
        z = PCA(n_components=2).fit_transform(x)
        for features, suffix in [(x, ""), (z, "_pca")]:
            labels = KMeans(3, random_state=42, n_init=10).fit_predict(features)
            records[type(transform).__name__+suffix] = dict(
                silhouette=metrics.silhouette_score(features, labels),
                homogeneity=metrics.homogeneity_score(truth, labels),
                completeness=metrics.completeness_score(truth, labels),
                v_measure=metrics.v_measure_score(truth, labels),
                ari=metrics.adjusted_rand_score(truth, labels),
                nmi=metrics.normalized_mutual_info_score(truth, labels))
    return records


def shapes():
    x, y = make_moons(300, noise=.045, random_state=42)
    models = [KMeans(2, n_init=10, random_state=42), AgglomerativeClustering(2),
              DBSCAN(eps=.18), OPTICS(min_samples=8), GaussianMixture(2, random_state=42),
              MeanShift(bandwidth=.6), BisectingKMeans(2, random_state=42),
              MiniBatchKMeans(2, random_state=42, n_init=3, batch_size=64)]
    result = {}
    for model in models:
        labels = model.fit_predict(x)
        result[type(model).__name__] = dict(groups=len(set(labels)-{-1}),
                                           noise=int(sum(labels == -1)),
                                           ari=metrics.adjusted_rand_score(y, labels))
    return result


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        weighted = KMeans(1, n_init=1, random_state=42).fit(
            np.array([[0.], [10.]]), sample_weight=[3, 1])
        save("experiments.json", dict(comparison=compare(), trials=sweep(), iris=iris(),
                                      moons=shapes(), weighted_center=weighted.cluster_centers_.item()))
