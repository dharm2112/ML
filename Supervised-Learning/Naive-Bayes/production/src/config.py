from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs"
VERSION = "spam-mnb-v1"
MODEL = ROOT / "production" / "models" / (VERSION + ".joblib")
SEED = 42
GRID = {"nb__alpha": [0.1, 0.5, 1., 2.], "nb__fit_prior": [True, False]}
