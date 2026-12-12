"""Batch monitoring demonstration: missingness, mean shifts, new categories."""
import json
import joblib
import numpy as np

from .config import MODEL_PATH, ROOT
from .data_loader import load_dataset, validate_input


def build_reference(frame, schema):
    return {
        "missing_rates": frame.isna().mean().to_dict(),
        "numeric": {col: {"mean": float(frame[col].mean()), "std": float(frame[col].std(ddof=0))} for col in schema["numeric"]},
        "categories": {col: sorted(frame[col].dropna().unique().tolist()) for col in schema["categorical"]},
    }


def drift_report(frame, reference, schema):
    frame = validate_input(frame, schema)
    report = {"rows": len(frame), "numeric_mean_shift_std": {}, "unseen_category_rate": {}, "missing_rate_change": {}, "alerts": []}
    for col, baseline in reference["numeric"].items():
        current = frame[col].mean()
        scale = baseline["std"]
        if np.isnan(current):
            shift = None
        elif scale > 0:
            shift = float(abs(current - baseline["mean"]) / scale)
        else:
            shift = 0.0 if current == baseline["mean"] else None
        report["numeric_mean_shift_std"][col] = shift
        if shift is None or shift > 1.0:
            report["alerts"].append(f"Review numeric distribution: {col}")
    for col, known in reference["categories"].items():
        rate = float((frame[col].notna() & ~frame[col].isin(known)).mean())
        report["unseen_category_rate"][col] = rate
        if rate > 0.05:
            report["alerts"].append(f"Review unseen categories: {col}")
    for col, rate in reference["missing_rates"].items():
        delta = float(frame[col].isna().mean() - rate)
        report["missing_rate_change"][col] = delta
        if abs(delta) > 0.1:
            report["alerts"].append(f"Review missingness: {col}")
    return report


if __name__ == "__main__":
    bundle = joblib.load(MODEL_PATH)
    X, y = load_dataset("loan", "test")
    report = drift_report(X, bundle["reference"], bundle["schema"])
    from .evaluate import classification_metrics
    report["labeled_batch_performance"] = classification_metrics(y, bundle["pipeline"].predict(X), bundle["pipeline"].predict_proba(X))
    (ROOT / "outputs" / "monitoring.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
