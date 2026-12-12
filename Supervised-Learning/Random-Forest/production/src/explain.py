"""Exact interventional SHAP for a small raw-feature schema (no shap dependency)."""
import json
from math import factorial
import numpy as np
from .config import ROOT
from .data_loader import validate_input, load_dataset
from .predict import load_model


def exact_shap(frame, bundle):
    """Enumerate all coalitions against the saved empirical background.

    Explains class-1 probability. Categorical columns stay grouped as raw features.
    Exponential complexity: at most eight features and ten query rows here.
    """
    X = validate_input(frame, bundle["schema"])
    background = validate_input(bundle["background"], bundle["schema"])
    d = len(X.columns)
    if d > 8 or len(X) > 10:
        raise ValueError("Exact teaching explainer supports <=8 features and <=10 rows")
    model = bundle["pipeline"]
    if list(model.classes_) != [0, 1]:
        raise ValueError("Explainer requires binary classes [0, 1]")
    results = []
    for _, query in X.iterrows():
        values = np.zeros(2 ** d)
        for mask in range(2 ** d):
            hybrid = background.copy()
            for feature, name in enumerate(X.columns):
                if mask & (1 << feature):
                    hybrid[name] = query[name]
            values[mask] = model.predict_proba(hybrid)[:, 1].mean()
        phi = np.zeros(d)
        for feature in range(d):
            for mask in range(2 ** d):
                if not mask & (1 << feature):
                    size = mask.bit_count()
                    weight = factorial(size) * factorial(d - size - 1) / factorial(d)
                    phi[feature] += weight * (values[mask | (1 << feature)] - values[mask])
        results.append({"base_probability": float(values[0]), "probability": float(values[-1]),
                        "shap_values": dict(zip(X.columns, phi.tolist())),
                        "additivity_error": float(values[0] + phi.sum() - values[-1])})
    return results


if __name__ == "__main__":
    bundle = load_model()
    X, _ = load_dataset(split="test")
    result = exact_shap(X.head(3), bundle)
    (ROOT / "outputs" / "shap_explanations.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
