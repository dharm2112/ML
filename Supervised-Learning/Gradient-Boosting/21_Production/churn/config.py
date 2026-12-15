from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "20_Projects/data"
OUT = ROOT / "outputs"
VERSION = "churn-gb-v1"
MODEL = ROOT / "21_Production/models" / (VERSION + ".joblib")
SEED = 42
FEATURES = ["tenure_months", "monthly_charge", "support_calls", "contract"]
CONTRACTS = ["monthly", "annual", "two_year"]
GRID = {"gb__max_depth": [1, 2, 3], "gb__learning_rate": [.04, .12],
        "gb__n_estimators": [40, 80], "gb__min_samples_leaf": [5, 15]}
