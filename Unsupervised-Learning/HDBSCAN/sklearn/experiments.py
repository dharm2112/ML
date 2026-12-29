import sys
from pathlib import Path

import hdbscan
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from segments import FIG, OUT, summary
from sklearn.cluster import DBSCAN, OPTICS, AgglomerativeClustering, KMeans
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score, davies_bouldin_score, calinski_harabasz_score)


def sample():
    return make_blobs(500, centers=[(-4, 0), (-3, 0), (2, 3), (4, -2)],
                      cluster_std=[.12, .17, .75, 1.3], random_state=42)


def evaluate(x, y, model):
    labels = model.fit_predict(x)
    keep = labels >= 0
    result = summary(labels)
    result.pop("counts")
    result.update(ari=adjusted_rand_score(y, labels), nmi=normalized_mutual_info_score(y, labels))
    if 1 < result["clusters"] < keep.sum():
        data, ids = x[keep], labels[keep]
        result.update(silhouette=silhouette_score(data, ids, metric=getattr(model, "metric", "euclidean")),
                      db=davies_bouldin_score(data, ids), ch=calinski_harabasz_score(data, ids))
    if len(getattr(model, "cluster_persistence_", [])):
        result["mean_persistence"] = model.cluster_persistence_.mean()
    return result


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    x, y = sample()
    rows = []
    for size in (10, 50, 150):
        for k in (5, 20):
            for method in ("eom", "leaf"):
                for metric in ("euclidean", "manhattan"):
                    model = hdbscan.HDBSCAN(min_cluster_size=size, min_samples=k,
                                             metric=metric, cluster_selection_method=method)
                    rows.append(dict(size=size, k=k, method=method, metric=metric,
                                     **evaluate(x, y, model)))
    pd.DataFrame(rows).to_csv(OUT / "tuning.csv", index=False)
    models = {"K-Means": KMeans(4, n_init=10, random_state=42),
              "Ward": AgglomerativeClustering(4), "DBSCAN": DBSCAN(eps=.35),
              "OPTICS": OPTICS(min_samples=5, min_cluster_size=30),
              "HDBSCAN": hdbscan.HDBSCAN(min_cluster_size=30, min_samples=5)}
    results = {name: evaluate(x, y, m) for name, m in models.items()}
    pd.DataFrame(results).T.to_csv(OUT / "comparison.csv")
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.6), sharex=True, sharey=True, layout="constrained")
    for ax, (name, m) in zip(axes, models.items()):
        for label in np.unique(m.labels_):
            style = dict(marker="x", color="gray") if label == -1 else {}
            ax.scatter(*x[m.labels_ == label].T, s=7, **style)
        ax.set_title(f"{name}\n{results[name]['noise_percent']}% noise")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "comparison.png", dpi=140)
