"""Binary evaluation with explicit probability/class ordering."""
import json
import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss, precision_recall_fscore_support, roc_auc_score

from .config import MODEL_PATH, ROOT
from .data_loader import load_dataset


def classification_metrics(y, predictions, probabilities):
    precision, recall, f1, _ = precision_recall_fscore_support(y, predictions, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y, predictions)), "precision_macro": float(precision),
            "recall_macro": float(recall), "f1_macro": float(f1),
            "confusion_matrix": confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
            "roc_auc": float(roc_auc_score(y, probabilities[:, 1])) if len(set(y)) == 2 else None,
            "log_loss": float(log_loss(y, probabilities, labels=[0, 1]))}


def evaluate(path=MODEL_PATH):
    bundle = joblib.load(path)
    X, y = load_dataset("loan", "test")
    pipeline = bundle["pipeline"]
    predicted, proba = pipeline.predict(X), pipeline.predict_proba(X)
    metrics = classification_metrics(y, predicted, proba)
    metrics.update(best_params=bundle["best_params"], cv_f1_macro=bundle["cv_f1_macro"], model_version=bundle["model_version"], versions=bundle["versions"])
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs" / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    X.assign(actual=y.to_numpy(), predicted=predicted, probability_approved=proba[:, 1]).to_csv(ROOT / "outputs" / "expected_predictions.csv", index=False)
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    evaluate()
