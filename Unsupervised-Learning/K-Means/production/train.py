import joblib
import numpy as np
import sklearn
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from segments import MODEL, choose, mall, preprocess, save


def train(path=MODEL):
    x = mall()
    with threadpool_limits(limits=1):
        search = choose(preprocess().fit_transform(x))
        k = search["selected"]
        pipe = Pipeline([("scale", preprocess()), ("cluster", KMeans(k, n_init=10, random_state=42))])
        labels = pipe.fit_predict(x)
        distances = pipe.transform(x).min(axis=1)
    shares = np.bincount(labels, minlength=k)/len(x)
    profile = x.assign(cluster=labels).groupby("cluster").mean().round(2)
    profile["count"] = np.bincount(labels, minlength=k)
    search.update(profiles=profile.reset_index().to_dict("records"),
                  radius95=float(np.quantile(distances,.95)))
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(version="mall-v1", sklearn=sklearn.__version__, pipe=pipe,
                     shares=shares, radius95=search["radius95"]), path)
    return search


if __name__ == "__main__":
    result = train()
    save("mall.json", result)
    print(result["selected"], result["gap_k"], result["profiles"])
