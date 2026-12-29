"""Three offline studies. Run from the module root."""
import sys
from pathlib import Path
import hdbscan
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import RobustScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from segments import DATA, OUT, FIG, summary, save
from train import train


def anomalies():
    df = pd.read_csv(DATA / "fraud_train.csv")
    x = RobustScaler().fit_transform(df[["amount", "transactions_day", "distance_km"]])
    model = hdbscan.HDBSCAN(min_cluster_size=12, min_samples=5).fit(x)
    ranked = df.assign(score=model.outlier_scores_, segment=model.labels_).sort_values(
        "score", ascending=False)
    ranked.to_csv(OUT / "ranked.csv", index_label="row")
    return dict(summary(model.labels_), positives_top15=int(ranked.head(15).fraudulent.sum()),
                positives_total=int(df.fraudulent.sum()))


def locations():
    coords = pd.read_csv(DATA / "locations.csv")
    coords.loc[len(coords)] = [23.5, 73.1]
    model = hdbscan.HDBSCAN(min_cluster_size=12, min_samples=6, metric="haversine",
                            algorithm="prims_balltree")
    labels = model.fit_predict(np.radians(coords.to_numpy()))
    coords.assign(zone=labels).to_csv(OUT / "zones.csv", index=False)
    return summary(labels)


if __name__ == "__main__":
    train()
    save("projects.json", dict(gps=locations(), transactions=anomalies()))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for ax, file, x, y, key in zip(axes, ["customers", "ranked", "zones"],
                                   ["orders", "amount", "longitude"],
                                   ["total", "distance_km", "latitude"],
                                   ["segment", "score", "zone"]):
        df = pd.read_csv(OUT / (file + ".csv"))
        if key == "score":
            dots = ax.scatter(df[x], df[y], c=df.score, cmap="magma")
            fig.colorbar(dots, ax=ax, label="Outlier score")
        else:
            for label, part in df.groupby(key):
                style = dict(color="gray", marker="x", label="Noise") if label == -1 else {}
                ax.scatter(part[x], part[y], s=14, **style)
            if -1 in df[key].values:
                ax.legend()
        ax.set(xlabel=x, ylabel=y, title=file.title())
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "projects.png", dpi=130)
