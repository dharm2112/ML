"""Offline location and anomaly exercises. Customer fitting is in production/train.py."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, OPTICS
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"production"))
from segments import ROOT, FIG, save

DATA = ROOT/"datasets"


def locations():
    rng = np.random.default_rng(42)
    centers = [(23.03,72.55), (23.03,72.557), (23.055,72.585)]
    coords = np.vstack([rng.normal(c, s, (60,2)) for c,s in zip(centers,[.001,.001,.008])])
    pd.DataFrame(coords, columns=["latitude","longitude"]).to_csv(DATA/"locations.csv", index=False)
    x = np.radians(coords)
    params = dict(metric="haversine", algorithm="ball_tree", min_samples=7)
    models = [("OPTICS Xi", OPTICS(**params, min_cluster_size=30, xi=.05)),
              ("DBSCAN 150 m", DBSCAN(**params, eps=.15/6371.0088)),
              ("DBSCAN 600 m", DBSCAN(**params, eps=.6/6371.0088))]
    results = {}
    fig, axes = plt.subplots(1,3,figsize=(12,4.5),layout="constrained",sharey=True)
    for ax,(name, model) in zip(axes, models):
        labels = model.fit_predict(x)
        results[name] = dict(groups=len(set(labels)-{-1}), noise=int(sum(labels == -1)),
                             sparse_assigned=int(sum(labels[120:] >= 0)))
        for j in np.unique(labels):
            lat,lon = coords[labels==j].T
            ax.scatter(lon,lat,marker="x" if j==-1 else "o", s=16,
                       color="gray" if j==-1 else plt.cm.tab10(j))
        ax.set_aspect(1/np.cos(np.radians(23)))
        ax.ticklabel_format(useOffset=False)
        ax.set(title=name, xlabel="Longitude (degrees east)")
        ax.grid(alpha=.15)
    axes[0].set_ylabel("Latitude (degrees north)")
    fig.savefig(FIG/"gps.png",dpi=140)
    plt.close(fig)
    return results


def anomalies():
    df = pd.read_csv(DATA/"fraud_train.csv")
    fields = ["amount","transactions_day","distance_km"]
    prep = make_pipeline(SimpleImputer(strategy="median"), RobustScaler())
    x = prep.fit_transform(np.log1p(df[fields]))
    model = OPTICS(min_samples=8, min_cluster_size=20).fit(x)
    reach = model.reachability_
    finite = np.isfinite(reach)
    threshold = np.quantile(reach[finite], .95)
    flags = finite & (reach >= threshold)
    noise = model.labels_ == -1
    top = np.flatnonzero(finite)[np.argsort(-reach[finite])[:5]]
    order = model.ordering_
    fig, ax = plt.subplots(figsize=(9,3.6),layout="constrained")
    ax.scatter(np.arange(len(order)), reach[order], s=12,
               c=np.where(noise[order], "#aa4c26", "#176779"))
    ax.axhline(threshold, color="black", ls="--", label="95th percentile of finite reachability")
    ax.set(xlabel="Ordering position", ylabel="Reachability", title="Orange marks Xi noise")
    ax.legend()
    fig.savefig(FIG/"transactions.png",dpi=140)
    plt.close(fig)
    return dict(threshold=float(threshold), top_rows=top.tolist(),
                top_reach=reach[top].tolist(), roots=np.flatnonzero(~finite).tolist(),
                flagged=int(sum(flags)), noise=int(sum(noise)), overlap=int(sum(noise & flags)),
                flag_matrix=confusion_matrix(df.fraudulent,flags).tolist(),
                noise_matrix=confusion_matrix(df.fraudulent,noise).tolist())


if __name__ == "__main__":
    FIG.mkdir(parents=True,exist_ok=True)
    save("projects.json", dict(gps=locations(), transactions=anomalies()))
