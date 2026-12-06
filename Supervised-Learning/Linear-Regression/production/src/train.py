"""Model training and artifact serialization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LinearRegression

from src.config import DEFAULT_CONFIG, PipelineConfig, get_logger
from src.data_loader import load_csv
from src.preprocessing import prepare_training_data

logger = get_logger(__name__)


def train_model(
    config: PipelineConfig = DEFAULT_CONFIG,
    save_artifact: bool = True,
) -> dict[str, Any]:
    """Train a LinearRegression model and optionally serialize the bundle."""
    np.random.seed(config.random_seed)

    logger.info("Loading training dataset from %s", config.train_path)
    train_df = load_csv(config.train_path)

    X_train, y_train = prepare_training_data(
        train_df, config.feature_columns, config.target_column
    )

    model = LinearRegression(fit_intercept=config.fit_intercept)
    model.fit(X_train, y_train)

    bundle: dict[str, Any] = {
        "model": model,
        "feature_columns": list(config.feature_columns),
        "target_column": config.target_column,
        "random_seed": config.random_seed,
    }

    if save_artifact:
        model_path = Path(config.model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, model_path)
        logger.info("Saved trained model bundle to %s", model_path)

    logger.info(
        "Training complete | coef=%s | intercept=%.6f",
        model.coef_.tolist(),
        float(model.intercept_),
    )
    return bundle


if __name__ == "__main__":
    train_model()
