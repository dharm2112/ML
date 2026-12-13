import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score
from .config import OUTPUT
from .data_loader import load_split, validate
from .predict import predict
from .utils import load_model, logger, save_json


def monitor(frame, bundle, y=None):
    X = validate(frame, bundle["columns"])
    labels, scores = predict(X, bundle)
    shifts = {}
    for name in X:
        scale = bundle["std"][name]
        shift = abs(X[name].mean() - bundle["mean"][name])
        shifts[name] = float(shift / scale) if scale and np.isfinite(shift) else None
    report = dict(rows=len(X), positive_rate=float(labels.mean()), mean_shift_sd=shifts,
                  missing_rates=X.isna().mean().to_dict(),
                  review=[k for k, v in shifts.items() if v is None or v > 1])
    if y is not None:
        report["classification"] = classification_report(y, labels, labels=[0, 1], output_dict=True, zero_division=0)
        report["confusion_matrix"] = confusion_matrix(y, labels, labels=[0, 1]).tolist()
        report["roc_auc"] = float(roc_auc_score(y, scores)) if len(set(y)) == 2 else None
        report["average_precision"] = float(average_precision_score(y, scores)) if len(set(y)) == 2 else None
    return report


if __name__ == "__main__":
    log = logger()
    bundle = load_model()
    _, X, _, y = load_split()
    report = monitor(X, bundle, y)
    save_json(OUTPUT / "metrics.json", report)
    labels, scores = predict(X, bundle)
    X.assign(actual=y, predicted=labels, p_malignant=scores).to_csv(OUTPUT / "expected_predictions.csv", index_label="row")
    log.info("Held-out AUC %.4f, review %s", report["roc_auc"], report["review"])
