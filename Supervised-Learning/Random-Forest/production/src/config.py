from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
MODEL_VERSION = "rf-loan-v1"
SCHEMA_VERSION = 1
MODEL_PATH = ROOT / "outputs" / f"{MODEL_VERSION}.joblib"
SCHEMAS = {
    "loan": {"numeric": ["income", "debt_ratio", "credit_score"], "categorical": ["employment"], "target": "approved", "task": "classification"},
    "churn": {"numeric": ["tenure_months", "monthly_charge", "support_calls"], "categorical": ["contract"], "target": "churned", "task": "classification"},
    "credit": {"numeric": ["income", "debt_ratio", "late_payments"], "categorical": ["employment"], "target": "defaulted", "task": "classification"},
    "fraud": {"numeric": ["amount", "transactions_day", "distance_km"], "categorical": ["channel"], "target": "fraudulent", "task": "classification"},
    "housing": {"numeric": ["area", "bedrooms", "age", "bathrooms", "location_score", "decorative_index"], "categorical": [], "target": "price", "task": "regression"},
    "student": {"numeric": ["study_hours", "attendance", "prior_score"], "categorical": ["study_mode"], "target": "score", "task": "regression"},
    "sales": {"numeric": ["advertising", "price", "footfall"], "categorical": ["promotion"], "target": "units", "task": "regression"},
    "crop": {"numeric": ["rainfall_mm", "temperature_c", "fertilizer"], "categorical": ["soil"], "target": "yield_tonnes_ha", "task": "regression"},
}
