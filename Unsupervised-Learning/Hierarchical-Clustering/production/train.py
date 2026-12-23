"""Fit the historical partition and a separate prototype assignment rule."""
import joblib
import numpy as np
import sklearn
from sklearn.cluster import AgglomerativeClustering
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist

from segments import MODEL, mall, save


def train(path=MODEL):
    frame = mall()
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    x = prep.fit_transform(frame)
    scores = {}
    for k in range(2, 10):
        labels = AgglomerativeClustering(k, linkage="ward").fit_predict(x)
        scores[k] = silhouette_score(x, labels)
    k = max(scores, key=scores.get)
    tree = AgglomerativeClustering(k, linkage="ward", compute_distances=True).fit(x)
    labels = tree.labels_
    centers = np.array([x[labels == j].mean(0) for j in range(k)])
    matrix = cdist(x, centers)
    assigned = matrix.argmin(1)
    profiles = frame.assign(group=labels).groupby("group").mean().round(2)
    profiles["count"] = np.bincount(labels)

    # Compare refits on overlapping rows, ignoring arbitrary ID permutations.
    rng = np.random.default_rng(42)
    stability = []
    for _ in range(10):
        subset = rng.choice(len(x), int(.8*len(x)), replace=False)
        local = StandardScaler().fit_transform(frame.iloc[subset])
        other = AgglomerativeClustering(k, linkage="ward").fit_predict(local)
        stability.append(adjusted_rand_score(labels[subset], other))

    path.parent.mkdir(exist_ok=True, parents=True)
    joblib.dump(dict(version="ward-v1", sklearn=sklearn.__version__, prep=prep, tree=tree,
                     centers=centers, shares=np.bincount(assigned, minlength=k)/len(x),
                     radius95=float(np.quantile(matrix.min(1), .95))), path)
    return dict(selected=k, silhouette=scores, profiles=profiles.reset_index().to_dict("records"),
                prototype_agreement=float((assigned == labels).mean()), subsample_ari=stability,
                mean_ari=float(np.mean(stability)))


if __name__ == "__main__":
    result = train()
    save("mall.json", result)
    print(result)
