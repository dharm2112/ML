"""Fit a density partition. Store historical results separately from the core lookup."""
import joblib
import numpy as np
import sklearn
from sklearn.cluster import DBSCAN, KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from segments import MODEL, mall, save
from predict import assign, shares


def train(path=MODEL):
    frame = mall()
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    x = prep.fit_transform(frame)
    model = DBSCAN(eps=.35, min_samples=5, algorithm="kd_tree").fit(x)
    labels = model.labels_
    ids = model.core_sample_indices_
    k = len(set(labels)-{-1})
    bundle = dict(version="dbscan-v1", sklearn=sklearn.__version__, prep=prep, eps=model.eps,
                  min_samples=model.min_samples, cores=model.components_, core_labels=labels[ids], k=k)
    replay, _, _ = assign(x, bundle)
    bundle["shares"] = shares(replay, k)
    path.parent.mkdir(exist_ok=True, parents=True)
    joblib.dump(bundle, path)
    profile = frame.assign(group=labels).groupby("group").mean().round(2)
    profile["count"] = frame.groupby(labels).size()
    with threadpool_limits(limits=1):
        km = KMeans(5, n_init=10, random_state=42).fit_predict(x)
    keep = labels >= 0
    return dict(eps=model.eps, min_samples=model.min_samples, groups=k,
                core=len(ids), border=int(keep.sum()-len(ids)), noise=int((~keep).sum()),
                profiles=profile.reset_index().to_dict("records"),
                replay_agreement=float((labels == replay).mean()),
                kmeans_ari_assigned=adjusted_rand_score(labels[keep], km[keep]),
                labels=labels.tolist(), core_indices=ids.tolist())


if __name__ == "__main__":
    report = train()
    save("mall.json", report)
    print(report["profiles"], report["replay_agreement"], report["kmeans_ari_assigned"])
