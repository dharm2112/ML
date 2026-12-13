from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs"
VERSION = "svc-wisconsin-v1"
MODEL = ROOT / "production" / "models" / (VERSION + ".joblib")
SEED = 42
GRID = [
    {"svc__kernel": ["linear"], "svc__C": [0.1, 1, 10]},
    {"svc__kernel": ["rbf"], "svc__C": [0.1, 1, 10], "svc__gamma": [0.001, 0.03, 0.3]},
]
