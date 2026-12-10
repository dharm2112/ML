"""Paths resolve relative to this module, independent of the working directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "outputs" / "knn_iris.joblib"
SEED = 42
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
