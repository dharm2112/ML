"""Save a reference ordering for the batch refit example."""
import joblib
import numpy as np
import sklearn
from sklearn.cluster import OPTICS
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from segments import mall, MODEL, save

PARAMS = dict(min_samples=8, min_cluster_size=15, xi=.05, cluster_method="xi",
              max_eps=np.inf, algorithm="kd_tree", n_jobs=1)


def train(path=MODEL):
    frame = mall()
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    x = prep.fit_transform(frame)
    model = OPTICS(**PARAMS).fit(x)
    labels = model.labels_
    assigned = labels >= 0
    profiles = frame.assign(group=labels).groupby("group").mean().round(2)
    profiles["count"] = frame.groupby(labels).size()
    rng = np.random.default_rng(42)
    scores = []
    for _ in range(5):
        order = rng.permutation(len(x))
        permuted = OPTICS(**PARAMS).fit_predict(x[order])
        scores.append(adjusted_rand_score(labels[order], permuted))
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(version="optics-v1", sklearn=sklearn.__version__, prep=prep,
                     reference=x, model=model), path)
    return dict(profiles=profiles.reset_index().to_dict("records"), labels=labels.tolist(),
                ordering=model.ordering_.tolist(), intervals=model.cluster_hierarchy_.tolist(),
                permutation_ari=scores, coverage=float(assigned.mean()),
                silhouette=silhouette_score(x[assigned], labels[assigned])
                if 1 < len(set(labels[assigned])) < assigned.sum() else None)


if __name__ == "__main__":
    report = train()
    save("mall.json", report)
    print(report["profiles"], report["permutation_ari"], report["silhouette"])
