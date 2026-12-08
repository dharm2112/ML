"""Model evaluation on held-out test data and metric/prediction export."""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import DEFAULT_CONFIG, PipelineConfig, get_logger
from src.data_loader import load_csv
from src.preprocessing import prepare_training_data
from src.train import train_model

logger = get_logger(__name__)


def evaluate_model(
    config: PipelineConfig = DEFAULT_CONFIG,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Evaluate the trained Elastic Net bundle on the test dataset."""
    if not config.model_path.exists():
        logger.info("Model artifact not found; training first.")
        train_model(config=config, save_artifact=True)

    bundle = joblib.load(config.model_path)
    pipeline = bundle["pipeline"]

    test_df = load_csv(config.test_path)
    X_test, y_test = prepare_training_data(
        test_df, config.feature_columns, config.target_column
    )

    y_pred = pipeline.predict(X_test)
    mse = float(mean_squared_error(y_test, y_pred))
    metrics: dict[str, Any] = {
        "model": "ElasticNet",
        "alpha": float(bundle["alpha"]),
        "l1_ratio": float(bundle["l1_ratio"]),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_test, y_pred)),
        "coefficients": bundle["coefficients"],
        "zeroed_features": bundle["zeroed_features"],
        "intercept": float(bundle["intercept"]),
    }

    if write_outputs:
        config.metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
        config.metrics_output_path.write_text(json.dumps(metrics, indent=2))

        pred_df = test_df[list(config.feature_columns)].copy()
        pred_df["actual_price"] = y_test.to_numpy()
        pred_df["predicted_price"] = np.round(y_pred, 4)
        pred_df.to_csv(config.predictions_output_path, index=False)
        logger.info("Wrote metrics to %s", config.metrics_output_path)

    return metrics


if __name__ == "__main__":
    result = evaluate_model()
    print(json.dumps(result, indent=2))
