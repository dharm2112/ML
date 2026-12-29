import sys
from pathlib import Path

import hdbscan
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from segments import FIG, OUT, save, summary
from hdbscan.prediction import all_points_membership_vectors

if __name__ == "__main__":
    x, _ = make_blobs(n_samples=500, centers=4, random_state=42)
    model = hdbscan.HDBSCAN(min_cluster_size=10, min_samples=5, prediction_data=True,
                            gen_min_span_tree=True)
    labels = model.fit_predict(x)
    soft = all_points_membership_vectors(model)
    save("library.json", dict(summary(labels), persistence=model.cluster_persistence_.tolist()))
    table = pd.DataFrame(soft, columns=[f"group_{i}" for i in range(soft.shape[1])])
    table.assign(x=x[:, 0], y=x[:, 1], label=labels, strength=model.probabilities_,
                 outlier=model.outlier_scores_).to_csv(OUT / "memberships.csv", index=False)
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), layout="constrained")
    for label in np.unique(labels):
        mask = labels == label
        style = dict(color="gray", marker="x") if label == -1 else {}
        axes[0, 0].scatter(*x[mask].T, s=8 + 23 * model.probabilities_[mask], **style)
    model.minimum_spanning_tree_.plot(axis=axes[0, 1], edge_cmap="viridis", node_size=8)
    model.single_linkage_tree_.plot(axis=axes[1, 0], colorbar=False)
    model.condensed_tree_.plot(axis=axes[1, 1], select_clusters=True)
    for ax, title in zip(axes.flat, ["Point size shows strength", "Mutual reachability MST",
                                     "Single linkage", "Condensed tree"]):
        ax.set_title(title)
    fig.savefig(FIG / "trees.png", dpi=125)
