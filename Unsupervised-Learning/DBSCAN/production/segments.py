from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = OUT / "visualizations"
MODEL = ROOT / "production/models/dbscan-v1.joblib"
FIELDS = ["income_k", "spending_score"]


def mall():
    data = pd.read_csv(ROOT / "datasets/Mall_Customers.csv")
    frame = data[["Annual Income (k$)", "Spending Score (1-100)"]].copy()
    frame.columns = FIELDS
    return frame


def save(name, values):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(values, indent=2, allow_nan=False)+"\n", encoding="utf8")
