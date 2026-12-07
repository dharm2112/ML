"""Model evaluation and metrics/predictions export."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import DEFAULT_CONFIG, PipelineConfig, get_logger
from src.data_loader import load_csv
from src.preprocessing import prepare_training_data

logger = get_logger(__name__)


def evaluate_model(
    config: PipelineConfig = DEFAULT_CONFIG,
    write_outputs: bool = True,
) -> dict[str, float | int]:
    """Evaluate the serialized model on the test set and export results."""
    model_path = Path(config.model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model artifact not found at {model_path}. Run training first."
        )

    bundle = joblib.load(model_path)
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]
    target_column = bundle["target_column"]

    logger.info("Loading test dataset from %s", config.test_path)
    test_df = load_csv(config.test_path)
    X_test, y_test = prepare_training_data(test_df, feature_columns, target_column)

    predictions = model.predict(X_test)

    mae = float(mean_absolute_error(y_test, predictions))
    mse = float(mean_squared_error(y_test, predictions))
    rmse = float(mse ** 0.5)
    r2 = float(r2_score(y_test, predictions))

    metrics: dict[str, float | int] = {
        "degree": int(bundle["degree"]),
        "ridge_alpha": float(bundle["ridge_alpha"]),
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
    }

    if write_outputs:
        metrics_path = Path(config.metrics_output_path)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

        preds_df = X_test.copy()
        preds_df["actual_salary"] = y_test.to_numpy()
        preds_df["predicted_salary"] = predictions

        preds_path = Path(config.predictions_output_path)
        preds_path.parent.mkdir(parents=True, exist_ok=True)
        preds_df.to_csv(preds_path, index=False)

        logger.info("Saved metrics to %s", metrics_path)
        logger.info("Saved predictions to %s", preds_path)

    logger.info("Evaluation metrics: %s", metrics)
    return metrics


if __name__ == "__main__":
    evaluate_model()
