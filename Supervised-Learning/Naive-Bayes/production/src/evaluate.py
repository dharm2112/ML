import csv
from time import perf_counter
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score, log_loss
from .config import OUTPUT
from .data_loader import split
from .predict import predict
from .utils import load, save_json, logger


def monitor(texts, bundle, labels=None):
    rows = predict(texts, bundle)
    predicted = [r["label"] for r in rows]
    scores = [r["spam_probability"] for r in rows]
    report = dict(rows=len(rows), version=bundle["version"],
                  no_known_terms_rate=sum(r["no_known_terms"] for r in rows) / len(rows),
                  predicted_spam_rate=predicted.count("spam") / len(rows),
                  training_spam_rate=bundle["training_spam_rate"])
    if labels is not None:
        if len(labels) != len(rows) or not set(labels) <= {"ham", "spam"}:
            raise ValueError("Expected one ham/spam label per message")
        y = [int(t == "spam") for t in labels]
        report.update(report=classification_report(labels, predicted, labels=["ham", "spam"], output_dict=True, zero_division=0),
                      matrix=confusion_matrix(labels, predicted, labels=["ham", "spam"]).tolist(),
                      auc=float(roc_auc_score(y, scores)) if len(set(y)) == 2 else None,
                      average_precision=float(average_precision_score(y, scores)) if len(set(y)) == 2 else None,
                      log_loss=float(log_loss(y, scores, labels=[0, 1])))
    return report


if __name__ == "__main__":
    _, X, _, y = split()
    bundle = load()
    report = monitor(X, bundle, y)
    save_json(OUTPUT / "metrics.json", report)
    start = perf_counter()
    rows = predict(X, bundle)
    logger().info("Batch of %d in %.3f ms", len(rows), 1000 * (perf_counter() - start))
    with (OUTPUT / "expected_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["actual", *rows[0]])
        writer.writeheader()
        writer.writerows(dict(actual=label, **row) for label, row in zip(y, rows))
