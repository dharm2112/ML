"""Shared feature contract and offline K selection."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = OUT / "visualizations"
MODEL = ROOT / "production/models/mall-v1.joblib"
FIELDS = ["income_k", "spending_score"]


def save(name, data):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")


def mall():
    frame = pd.read_csv(ROOT / "datasets/Mall_Customers.csv")
    x = frame[["Annual Income (k$)", "Spending Score (1-100)"]].copy()
    x.columns = FIELDS
    return x


def preprocess():
    return ColumnTransformer([("numeric", make_pipeline(SimpleImputer(strategy="median"),
                                                         StandardScaler()), FIELDS)])


def choose(x, limit=9, draws=10):
    rng = np.random.default_rng(42)
    refs = [rng.uniform(x.min(0), x.max(0), x.shape) for _ in range(draws)]
    scores = []
    for k in range(1, limit+1):
        model = KMeans(k, n_init=10, random_state=42).fit(x)
        logs = np.log([KMeans(k, n_init=10, random_state=42).fit(r).inertia_ for r in refs])
        row = dict(k=k, inertia=model.inertia_, gap=float(logs.mean()-np.log(model.inertia_)),
                   se=float(logs.std(ddof=1)*np.sqrt(1+1/draws)))
        if k > 1:
            row.update(silhouette=silhouette_score(x, model.labels_),
                       db=davies_bouldin_score(x, model.labels_),
                       ch=calinski_harabasz_score(x, model.labels_))
        scores.append(row)
    gap_k = next((a["k"] for a,b in zip(scores, scores[1:])
                  if a["gap"] >= b["gap"]-b["se"]), None)
    return dict(scores=scores, gap_k=gap_k, selected=max(scores[1:], key=lambda r:r["silhouette"])["k"])
