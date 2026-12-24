"""Simulated GPS observations and held-out transaction screening."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from segments import ROOT, FIG, save

DATA = ROOT / "datasets"


def geo():
    rng = np.random.default_rng(42)
    centers = [[23.03, 72.55], [23.05, 72.58], [23.01, 72.59]]
    coords = np.vstack([rng.normal(c, .0015, size=(45,2)) for c in centers] +
                       [[[23.06,72.54], [23.02,72.57], [23.00,72.55]]])
    pd.DataFrame(coords, columns=["latitude","longitude"]).to_csv(DATA/"locations.csv", index=False)
    labels = DBSCAN(eps=.35/6371.0088, min_samples=5, metric="haversine",
                    algorithm="ball_tree").fit_predict(np.radians(coords))
    fig, ax = plt.subplots(figsize=(7,5), layout="constrained")
    for j in sorted(set(labels)):
        lat, lon = coords[labels == j].T
        if j == -1:
            ax.scatter(lon, lat, marker="x", c="black", label="Isolated")
        else:
            ax.scatter(lon, lat, s=24, alpha=.7, label=f"Group {j}")
    ax.set_aspect(1/np.cos(np.deg2rad(coords[:,0].mean())))
    ax.set(xlabel="Longitude (degrees east)", ylabel="Latitude (degrees north)",
           title="Simulated GPS observations · 350 m radius")
    ax.ticklabel_format(useOffset=False)
    ax.grid(alpha=.2)
    ax.legend()
    fig.savefig(FIG/"locations.png", dpi=140)
    plt.close(fig)
    return dict(groups=len(set(labels)-{-1}), isolated=np.flatnonzero(labels==-1).tolist())


def transactions():
    fields = ["amount", "transactions_day", "distance_km"]
    train, test = [pd.read_csv(DATA/f"fraud_{part}.csv") for part in ("train", "test")]
    prep = make_pipeline(SimpleImputer(strategy="median"), RobustScaler())
    x = prep.fit_transform(np.log1p(train[fields]))
    new = prep.transform(np.log1p(test[fields]))
    model = DBSCAN(eps=.75, min_samples=6).fit(x)
    nearest = cdist(new, model.components_).min(axis=1)
    flag = nearest > model.eps
    truth = test.fraudulent
    pr, rc, f1, _ = precision_recall_fscore_support(truth, flag, average="binary", zero_division=0)
    fig, ax = plt.subplots(figsize=(7,4), layout="constrained")
    ax.hist(nearest, bins=22, color="#246983")
    ax.axvline(model.eps, color="#b53e13", ls="--", label="Screening radius")
    ax.set(xlabel="Distance to nearest training core", ylabel="Held-out transactions",
           title="Which transactions fall outside the reference neighborhoods?")
    ax.legend()
    fig.savefig(FIG/"transactions.png", dpi=140)
    plt.close(fig)
    return dict(training_noise=int(sum(model.labels_==-1)), flagged=np.flatnonzero(flag).tolist(),
                confusion=confusion_matrix(truth, flag).tolist(), precision=pr, recall=rc, f1=f1)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    save("projects.json", dict(gps=geo(), transactions=transactions()))
