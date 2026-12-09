"""Evaluation script computing classification metrics, confusion matrix, and predictions."""

from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import DEFAULT_CONFIG, PipelineConfig, get_logger
from .data_loader import load_dataset, split_features_target

logger = get_logger(__name__)


def evaluate_model(config: PipelineConfig = DEFAULT_CONFIG) -> dict[str, object]:
    """Load trained bundle, evaluate on test split, and save metrics + predictions."""
    if not config.model_path.exists():
        raise FileNotFoundError(
            f"Model bundle not found at {config.model_path}. Run 'python -m src.train' first."
        )

    bundle = joblib.load(config.model_path)
    pipeline = bundle["pipeline"]
    threshold = float(bundle.get("threshold", config.classification_threshold))

    test_df = load_dataset(config.test_path)
    X_test, y_test = split_features_target(test_df, config, require_target=True)
    y_true = y_test.to_numpy()

    y_prob_matrix = pipeline.predict_proba(X_test)
    y_prob = y_prob_matrix[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics: dict[str, object] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "log_loss": round(float(log_loss(y_true, y_prob_matrix)), 4),
        "threshold": threshold,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "best_params": bundle.get("best_params", {}),
    }

    config.metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
    config.metrics_output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    predictions_df = test_df.copy()
    predictions_df["predicted_prob"] = np.round(y_prob, 4)
    predictions_df["predicted_class"] = y_pred
    predictions_df.to_csv(config.predictions_output_path, index=False)

    logger.info("Evaluation metrics: %s", metrics)
    return metrics


def main() -> None:
    evaluate_model(DEFAULT_CONFIG)


if __name__ == "__main__":
    main()
