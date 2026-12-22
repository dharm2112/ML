"""Run after training. Plot every stored NumPy iteration and the fitted mall model."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT / "production"), str(ROOT / "from-scratch")])
from segments import FIG, OUT, mall
from predict import Service
from lloyd import Lloyd, sample, squared


def finish(fig, name):
    fig.savefig(FIG / name, dpi=140, bbox_inches="tight")
    plt.close(fig)


def iterations():
    x = sample()
    model = Lloyd().fit(x)
    fig, axes = plt.subplots(1, len(model.history_), figsize=(3.5*len(model.history_), 3.6),
                             sharex=True, sharey=True, layout="constrained")
    for i, (ax, c) in enumerate(zip(axes, model.history_)):
        d = squared(x, c)
        ax.scatter(*x.T, c=d.argmin(1), cmap="viridis", s=10)
        ax.scatter(*c.T, marker="X", s=125, color="tomato", edgecolor="black")
        ax.set_title(f"Step {i}   ·   WCSS {d.min(1).sum():.2f}")
        ax.set_aspect("equal")
    finish(fig, "iterations.png")


def selection():
    scores = json.loads((OUT/"mall.json").read_text())["scores"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    for ax, metric, title in zip(axes, ["inertia","silhouette","gap"],
                                 ["Within-cluster sum of squares","Mean silhouette","Gap ± adjusted error"]):
        rows = [r for r in scores if metric in r]
        ax.errorbar([r["k"] for r in rows], [r[metric] for r in rows],
                    yerr=[r["se"] for r in rows] if metric=="gap" else None, fmt="o-", color="#126579")
        ax.set(xlabel="K", title=title)
        ax.grid(alpha=.2)
    finish(fig, "selection.png")


def regions():
    pipe = Service().bundle["pipe"]
    model = pipe["cluster"]
    x = pipe["scale"].transform(mall())
    labels = model.labels_
    k = model.n_clusters
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    xx, yy = np.meshgrid(*[np.linspace(col.min()-.25, col.max()+.25, 200) for col in x.T])
    zz = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    colors = plt.get_cmap("tab10")
    axes[0].contourf(xx, yy, zz, levels=np.arange(k+1)-.5, colors=colors.colors[:k], alpha=.17)
    axes[0].scatter(*x.T, color=colors(labels), s=15)
    axes[0].scatter(*model.cluster_centers_.T, marker="X", color="black", s=85)
    axes[0].set(title="Nearest-center regions", xlabel="Income (scaled)", ylabel="Spending (scaled)")
    s = silhouette_samples(x, labels)
    offset = 0
    for j in range(k):
        vals = np.sort(s[labels==j])
        axes[1].barh(np.arange(len(vals))+offset, vals, color=colors(j), height=1)
        offset += len(vals)+4
    axes[1].axvline(s.mean(), color="black", linestyle="--")
    axes[1].set(title="Individual silhouettes", xlabel="Coefficient", yticks=[])
    axes[2].bar(range(k), np.bincount(labels), color=colors(np.arange(k)))
    axes[2].set(title="Segment size", xlabel="Cluster ID", ylabel="Customers", xticks=range(k))
    finish(fig, "mall.png")


def projection():
    x = StandardScaler().fit_transform(load_iris().data)
    model = KMeans(3, random_state=42, n_init=10).fit(x)
    pca = PCA(2).fit(x)
    fig, ax = plt.subplots(figsize=(6,4), layout="constrained")
    ax.scatter(*pca.transform(x).T, c=model.labels_, cmap="viridis")
    ax.scatter(*pca.transform(model.cluster_centers_).T, marker="X", color="tomato", s=110)
    ax.set(title="Iris groups fitted in four dimensions", xlabel="PC 1", ylabel="PC 2")
    finish(fig, "pca.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        iterations()
        selection()
        regions()
        projection()
