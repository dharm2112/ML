from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
ROOT = HOME.parent
DATA = ROOT / "23_Projects/data"
OUT = ROOT / "outputs"
VERSION = "churn-xgb-v1"
MODELS = HOME / "models" / VERSION
SEED = 42
NUM = ["tenure_months", "monthly_charge", "support_calls"]
CONTRACTS = ["monthly", "annual", "two_year"]
FIELDS = NUM + ["contract"]
GRID = {"model__max_depth": [1, 2, 3], "model__n_estimators": [35, 75],
        "model__reg_lambda": [1, 5], "model__learning_rate": [.06, .15]}
