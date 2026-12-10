"""Evaluate the untouched test split and write reproducible metrics/predictions."""
import json

import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .config import MODEL_PATH, ROOT
from .data_loader import load_split, validate_input


def evaluate(path=MODEL_PATH):
    bundle = joblib.load(path)
    _, X_test, _, y_test = load_split()
    predictions = bundle["pipeline"].predict(validate_input(X_test, bundle["feature_columns"]))
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, predictions, average="macro", zero_division=0)
    metrics = {"accuracy": float(accuracy_score(y_test, predictions)), "precision_macro": float(precision),
               "recall_macro": float(recall), "f1_macro": float(f1),
               "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
               "best_params": bundle["best_params"], "cv_f1_macro": bundle["cv_f1_macro"],
               "sklearn_version": bundle["sklearn_version"]}
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs" / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    X_test.assign(actual=y_test, predicted=predictions).to_csv(ROOT / "outputs" / "expected_predictions.csv", index=False)
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    evaluate()
