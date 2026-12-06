"""Batch and single-record inference using the serialized model bundle."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import DEFAULT_CONFIG, PipelineConfig, get_logger
from src.data_loader import load_csv
from src.preprocessing import prepare_features

logger = get_logger(__name__)


def load_model_bundle(model_path: Path = DEFAULT_CONFIG.model_path) -> dict[str, Any]:
    """Load the serialized model bundle from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    return joblib.load(path)


def predict_from_dataframe(
    df: pd.DataFrame,
    model_path: Path = DEFAULT_CONFIG.model_path,
) -> NDArray[np.float64]:
    """Generate predictions for a DataFrame using the saved model bundle."""
    bundle = load_model_bundle(model_path)
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    X = prepare_features(df, feature_columns)
    return model.predict(X)


def predict_from_csv(
    input_path: Path = DEFAULT_CONFIG.sample_input_path,
    model_path: Path = DEFAULT_CONFIG.model_path,
) -> pd.DataFrame:
    """Load an input CSV and return a DataFrame with predicted_score."""
    logger.info("Loading inference inputs from %s", input_path)
    input_df = load_csv(input_path)
    predictions = predict_from_dataframe(input_df, model_path=model_path)

    result_df = input_df.copy()
    result_df["predicted_score"] = predictions
    return result_df


if __name__ == "__main__":
    results = predict_from_csv()
    logger.info("Inference results:\n%s", results.to_string(index=False))
