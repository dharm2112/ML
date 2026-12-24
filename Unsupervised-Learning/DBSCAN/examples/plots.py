"""Render neighborhood geometry, the expansion trace and model comparisons."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from PIL import Image
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT/"production"), str(ROOT/"from-scratch")])
from density import Density, sample
from segments import FIG, mall


def finish(fig, name):
    fig.savefig(FIG/name, dpi=140, bbox_inches="tight")
    plt.close(fig)


def trace():
    x = sample()
    model = Density(trace=True).fit(x)
    frames = []
    for step, (i, labels, core) in enumerate(model.history_, 1):
        fig, ax = plt.subplots(figsize=(10, 3), dpi=100)
        ax.set(xlim=(-1.3,14.3), ylim=(-1.4,1.45), aspect="equal", yticks=[], xticks=x.ravel())
        ax.add_patch(Circle((x[i,0],0), 1, fc="#e2f0fd", ec="#2174ac", ls="--"))
        for j, (value, label) in enumerate(zip(x.ravel(), labels)):
            color = {-2:"#b2bec9", -1:"#9b2d43", 0:"#107867", 1:"#d47809"}[label]
            marker = "x" if label == -1 else ("o" if core[j] else "s")
            ax.scatter(value, 0, c=color, marker=marker, s=135, zorder=3)
        ax.set_title(f"Step {step}/{len(model.history_)}   ·   Inspect x = {int(x[i,0])}   ·   ε = 1, MinPts = 3")
        ax.set_xlabel("Gray = unassigned     × = noise so far     ● = core     ■ = border     Color = group")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy()).convert("RGB"))
        plt.close(fig)
    frames[0].save(FIG/"expansion.gif", save_all=True, append_images=frames[1:],
                   loop=0, duration=[1100]*(len(frames)-1)+[2800])
    frames[-1].save(FIG/"roles.png")


def shapes():
    x, _ = make_moons(300, noise=.045, random_state=42)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    for ax, model in zip(axes, [DBSCAN(eps=.18), KMeans(2, random_state=42, n_init=10)]):
        labels = model.fit_predict(x)
        ax.scatter(*x.T, c=labels, cmap="coolwarm", s=17)
        ax.set(title=type(model).__name__, aspect="equal", xticks=[], yticks=[])
    finish(fig, "moons.png")


def customers():
    raw = mall()
    x = StandardScaler().fit_transform(raw)
    fig, axes = plt.subplots(1, 3, figsize=(12,4), layout="constrained", sharey=True)
    for ax, e in zip(axes, [.18,.35,.45]):
        model = DBSCAN(eps=e, min_samples=5).fit(x)
        labels = model.labels_
        core = np.zeros(len(x), dtype=bool)
        core[model.core_sample_indices_] = True
        for mask, marker, name in [(core,"o","Core"), ((labels>=0)&~core,"^","Border"),
                                    (labels<0,"x","Noise")]:
            ax.scatter(*raw.values[mask].T, marker=marker, s=22, label=name,
                       color="gray" if name=="Noise" else plt.cm.tab10(labels[mask]))
        ax.set(title=f"ε = {e}   ·   {(labels<0).sum()} noise", xlabel="Annual income (k$)")
    axes[0].set_ylabel("Spending score")
    axes[-1].legend(fontsize=8)
    finish(fig,"mall.png")

    fig, (left,right) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    # Passing X explicitly includes each point itself in the five neighbors.
    d = NearestNeighbors(n_neighbors=5).fit(x).kneighbors(x)[0][:,-1]
    left.plot(np.sort(d), color="#17687b")
    left.axhline(.35,color="#a94511",ls="--",label="Trial ε = 0.35")
    left.set(xlabel="Rows sorted by distance", ylabel="Fifth distance including self")
    left.legend()
    for m in [3,5,8,12]:
        radii = np.arange(.1,.61,.025)
        rates = [(DBSCAN(eps=e,min_samples=m).fit_predict(x)==-1).mean() for e in radii]
        right.plot(radii,rates,label=f"MinPts {m}")
    right.set(xlabel="ε in scaled units",ylabel="Noise fraction")
    right.legend()
    finish(fig,"selection.png")


def projection():
    x, _ = make_moons(300, noise=.045, random_state=42)
    z = np.column_stack([x, .25*x[:,0] + .15*x[:,1]])
    labels = DBSCAN(eps=.18).fit_predict(z)
    fig = plt.figure(figsize=(10,4), layout="constrained")
    left = fig.add_subplot(121, projection="3d")
    left.scatter(*z.T, c=labels, cmap="coolwarm", s=12)
    left.set_title("Fit in three coordinates")
    right = fig.add_subplot(122)
    right.scatter(*PCA(2).fit_transform(z).T, c=labels, cmap="coolwarm", s=12)
    right.set(xlabel="PC 1", ylabel="PC 2", title="Same labels projected onto two axes")
    finish(fig,"projection.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        trace()
        shapes()
        customers()
        projection()
