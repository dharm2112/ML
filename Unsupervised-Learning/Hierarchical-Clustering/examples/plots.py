"""Render the hand example, all merge steps, linkage comparison and mall results."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT / "production"), str(ROOT / "from-scratch")])
from hierarchy import cut, sample
from predict import Service
from segments import FIG, mall


def finish(fig, name):
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def explain():
    x = sample()
    z = linkage(x, method="average")
    fig, (ax, steps) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    dendrogram(z, ax=ax, labels=["A (0)", "B (2)", "C (7)", "D (10)"],
               color_threshold=4, above_threshold_color="#34495e", leaf_font_size=10)
    ax.axhline(4, ls="--", color="#992747", label="Cut at 4")
    ax.set(title="Average linkage · two branches cross the cut", ylabel="Merge height",
           yticks=[0,2,3,4,7.5], ylim=(0,8.5))
    ax.legend(loc="upper right")
    for i in range(4):
        labels = cut(z, k=4-i)
        for j in np.unique(labels):
            group = x[labels == j, 0]
            steps.plot(group, np.full(len(group), 3-i), "o-", lw=4, ms=10, color=plt.cm.tab10(j))
    steps.set(xticks=x.ravel(), xticklabels=list("ABCD"), yticks=[3,2,1,0],
              yticklabels=["Start", "Merge at 2", "Merge at 3", "Merge at 7.5"],
              title="One fewer group after each merge", ylim=(-.4,3.4))
    steps.grid(axis="x", alpha=.2)
    finish(fig, "walkthrough.png")

    fig, axes = plt.subplots(1, 5, figsize=(13, 3.5), sharey=True, layout="constrained")
    for ax, method in zip(axes, ["single", "complete", "average", "centroid", "ward"]):
        tree = linkage(x, method=method)
        dendrogram(tree, ax=ax, labels=list("ABCD"), color_threshold=0, above_threshold_color="#086a70")
        ax.set_title(f"{method.title()}\nFinal height {tree[-1,2]:.2f}")
    axes[0].set_ylabel("Method-specific height")
    finish(fig, "linkages.png")


def customers():
    service = Service()
    frame = mall()
    tree = service.bundle["tree"]
    x = service.bundle["prep"].transform(frame)
    z = linkage(x, method="ward")
    k = tree.n_clusters_
    h = (z[-k,2]+z[1-k,2])/2
    labels = tree.labels_
    predicted = np.array(service.score(frame.to_dict("records"))["clusters"])
    diff = frame.loc[predicted != labels]
    print("Zero-based disagreements", diff.index.tolist())
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    dendrogram(z, ax=left, color_threshold=h, no_labels=True, above_threshold_color="#455a64")
    left.axhline(h, color="#992747", linestyle="--", label=f"Cut at {h:.2f}")
    left.set(title="Ward tree · 200 shoppers", ylabel="Ward height", xlabel="Leaves in tree order")
    left.legend()
    for j in range(k):
        right.scatter(*frame.loc[labels == j].values.T, label=f"Group {j}", s=19)
    right.scatter(*diff.values.T, edgecolor="black", facecolor="none", s=100, label="Proxy differs")
    right.set(xlabel="Annual income (thousands of dollars)", ylabel="Spending score",
              title="Original groups and nearest-centroid disagreements")
    right.legend(fontsize=8, ncol=2)
    finish(fig, "mall.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    explain()
    customers()
