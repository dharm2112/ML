import json
from pathlib import Path

import hdbscan
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
OUT = ROOT / "outputs"
FIG = OUT / "visualizations"
MODEL = ROOT / "production/models/hdbscan-v1.joblib"
FIELDS = ["days_since", "orders", "total"]


def customers():
    orders = pd.read_csv(DATA / "transactions.csv", parse_dates=["date"])
    df = orders.groupby("customer").agg(last_date=("date", "max"), orders=("amount", "size"),
                                        total=("amount", "sum"))
    df["days_since"] = (pd.Timestamp("2025-01-01") - df.last_date).dt.days
    return df[FIELDS]


def pipeline():
    config = json.loads((ROOT / "production/config.json").read_text())
    return make_pipeline(SimpleImputer(strategy="median"), RobustScaler(),
                         hdbscan.HDBSCAN(**config))


def predict(pipe, frame):
    x = pipe[:-1].transform(frame[FIELDS])
    return hdbscan.approximate_predict(pipe[-1], x)


def summary(labels):
    ids, counts = np.unique(labels, return_counts=True)
    return dict(rows=len(labels), clusters=int(sum(ids >= 0)),
                noise_percent=round(float(np.mean(labels == -1) * 100), 2),
                counts=dict(zip(map(str, ids), map(int, counts))))


def save(name, values):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf8")
