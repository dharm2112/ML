"""Two small offline experiments with known labels held out for evaluation."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from segments import FIG, ROOT, save

DATA = ROOT / "datasets"


def evaluate(truth, labels):
    return dict(ari=adjusted_rand_score(truth, labels), nmi=normalized_mutual_info_score(truth, labels),
                labels=labels.tolist())


def documents():
    frame = pd.read_csv(DATA / "documents.csv")
    vectorizer = TfidfVectorizer(stop_words="english")
    x = vectorizer.fit_transform(frame.text).toarray()  # Only 12 short documents.
    model = AgglomerativeClustering(3, linkage="average", metric="cosine")
    labels = model.fit_predict(x)
    terms = vectorizer.get_feature_names_out()
    top = [terms[np.argsort(-x[labels == j].mean(0))[:4]].tolist() for j in range(3)]
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    dendrogram(linkage(x, method="average", metric="cosine"), ax=ax,
               labels=[f"{i+1} {topic}" for i, topic in enumerate(frame.topic)], leaf_rotation=40)
    ax.set(title="Document tree · topics shown after fitting", ylabel="Average cosine distance")
    fig.savefig(FIG / "documents.png", dpi=140)
    plt.close(fig)
    return dict(**evaluate(frame.topic, labels), top_terms=top)


def expression():
    # Synthetic matrix only. No real organisms, genes or patient records.
    rng = np.random.default_rng(42)
    truth = np.repeat(["A", "B", "C"], 6)
    values = rng.normal(0, .6, (18, 12))
    for j in range(3):
        values[6*j:6*j+6, 4*j:4*j+4] += 2
    frame = pd.DataFrame(values, columns=[f"G{i+1}" for i in range(12)])
    frame.insert(0, "pattern", truth)
    frame.to_csv(DATA / "expression.csv", index=False)
    x = StandardScaler().fit_transform(frame.drop(columns="pattern"))
    tree = linkage(x, method="ward")
    labels = AgglomerativeClustering(3, linkage="ward").fit_predict(x)
    fig, (ax, heat) = plt.subplots(1, 2, figsize=(9, 6), layout="constrained",
                                   gridspec_kw={"width_ratios":[1, 2]})
    dendrogram(tree, orientation="left", ax=ax, no_labels=True)
    order = leaves_list(tree)
    view = heat.imshow(x[order], origin="lower", aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5)
    heat.set(xticks=range(12), xticklabels=frame.columns[1:], yticks=range(18),
             yticklabels=[f"S{i+1} ({truth[i]})" for i in order], title="Synthetic expression profiles")
    ax.set(xlabel="Ward height")
    fig.colorbar(view, ax=heat, label="Standardized value")
    fig.savefig(FIG / "expression.png", dpi=140)
    plt.close(fig)
    return evaluate(truth, labels)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    save("projects.json", dict(documents=documents(), expression=expression()))
