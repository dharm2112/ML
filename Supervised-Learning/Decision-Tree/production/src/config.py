from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "outputs" / "loan_tree.joblib"
SEED = 42
SCHEMAS = {
    "loan": {"numeric": ["income", "debt_ratio", "credit_score"], "categorical": ["employment"], "target": "approved"},
    "churn": {"numeric": ["tenure_months", "monthly_charge", "support_calls"], "categorical": ["contract"], "target": "churned"},
}
