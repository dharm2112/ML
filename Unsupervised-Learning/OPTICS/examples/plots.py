"""Render ordered reachability, core distances, extraction and spatial comparisons."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import OPTICS, DBSCAN, cluster_optics_dbscan

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT/p) for p in ("production", "from-scratch", "sklearn")])
from segments import FIG, mall
from predict import Service
from ordering import Ordering, sample
from experiments import generate, graph, xi_cut


def colors(labels):
    return [matplotlib.colors.to_rgba("#a3aab3") if j < 0 else plt.cm.tab10(int(j)%10) for j in labels]


def finish(fig, name):
    fig.savefig(FIG/name, dpi=140, bbox_inches="tight")
    plt.close(fig)


def hand():
    model = Ordering().fit(sample())
    order = model.ordering_
    fig, (ax, chart) = plt.subplots(2,1,figsize=(9,5.5),layout="constrained",
                                    gridspec_kw={"height_ratios":[1,3]})
    x = sample().ravel()
    ax.scatter(x, np.zeros(len(x)), c=colors(model.extract(5)), s=60)
    for i,v in enumerate(x):
        ax.text(v, .02 if i%2==0 else -.03, f"r{i}", ha="center")
    ax.set(xticks=x, yticks=[], title="Input coordinates and original row IDs", ylim=(-.055,.055))
    r = model.reachability_[order]
    c = model.core_distances_[order]
    idx = np.arange(len(x))
    chart.bar(idx, np.where(np.isfinite(r),r,0), color=colors(model.extract(5)[order]), label="Reachability")
    chart.scatter(idx,c, marker="D", color="#191f31", label="Core distance",zorder=4)
    for j in idx[~np.isfinite(r)]:
        chart.text(j,5.4,"∞",fontsize=16,ha="center")
    chart.set(xticks=idx, xticklabels=[f"r{i} · x={x[i]:g}" for i in order],
              xlabel="Processing order", ylabel="Distance", ylim=(0,6.2))
    chart.legend(loc="upper left",bbox_to_anchor=(1,1))
    finish(fig,"walkthrough.png")


def customers():
    model = Service().bundle["model"]
    o = model.ordering_
    r = model.reachability_[o]
    idx = np.arange(len(o))
    fig, axes = plt.subplots(3,1,figsize=(11,8),sharex=True,layout="constrained")
    for ax, xi in zip(axes,[.03,.05,.1]):
        labels, intervals = xi_cut(model,xi,15)
        ax.bar(idx, np.where(np.isfinite(r), r, 0), color=colors(labels[o]), width=1)
        ax.set(ylabel="Reachability",
               title=f"Xi = {xi}   ·   {len(intervals)} intervals   ·   {(labels==-1).sum()} noise rows")
        ax.text(0,.93,"∞",transform=ax.transAxes,va="top")
    axes[-1].set_xlabel("Ordering position · gray marks unassigned rows")
    finish(fig,"xi.png")
    fig, (left,right) = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    left.scatter(*mall().values.T,c=colors(model.labels_),s=22)
    left.set(xlabel="Annual income (k$)",ylabel="Spending score",title="Mall customers · Xi = 0.05")
    for j,(a,b) in enumerate(model.cluster_hierarchy_):
        right.plot([a,b],[j,j],lw=6,solid_capstyle="butt",color="#157579")
    right.set(title="Inclusive Xi intervals",xlabel="Ordering position",ylabel="Interval index")
    finish(fig,"mall.png")


def density():
    x, _ = generate()
    model = OPTICS(min_samples=8, min_cluster_size=40, xi=.05).fit(x)
    fig, axes = plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for ax, (title,labels) in zip(axes.ravel(), [
        ("OPTICS · Xi",model.labels_),
        ("OPTICS · cut at 0.8",cluster_optics_dbscan(**graph(model),eps=.8)),
        ("DBSCAN · radius 0.2",DBSCAN(eps=.2,min_samples=8).fit_predict(x)),
        ("DBSCAN · radius 0.8",DBSCAN(eps=.8,min_samples=8).fit_predict(x))]):
        ax.scatter(*x.T,c=colors(labels),s=14)
        ax.set_title(f"{title}   /   {(labels==-1).sum()} noise")
        ax.set_aspect("equal")
    finish(fig,"comparison.png")
    o = model.ordering_
    fig, (ax, plot) = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    dots = ax.scatter(*x[o].T,c=np.arange(len(x)),cmap="viridis",s=16)
    fig.colorbar(dots,ax=ax,label="Processing position")
    ax.set_title("Where does the ordering travel?")
    plot.plot(model.reachability_[o],label="Reachability",color="#14786b")
    plot.plot(model.core_distances_[o],label="Core distance",color="#c55a29",alpha=.75)
    plot.set(xlabel="Ordering position",ylabel="Distance",title="Dense and sparse valleys")
    plot.legend()
    finish(fig,"ordering.png")
    fig = plt.figure(figsize=(8,5),layout="constrained")
    ax = fig.add_subplot(projection="3d")
    ax.scatter(*x.T,model.core_distances_,c=colors(model.labels_),s=14)
    ax.set(xlabel="x",ylabel="y",zlabel="Core distance",title="Local scale above each observation")
    finish(fig,"surface.png")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True,parents=True)
    hand()
    customers()
    density()
