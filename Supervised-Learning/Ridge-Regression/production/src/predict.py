"""Inference helpers for Ridge Regression."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.data_loader import load_csv
from src.preprocessing import prepare_features
from src.train import train_model


def predict_from_dataframe(
    df: pd.DataFrame,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Run Ridge Regression inference on a validated DataFrame."""
    if not config.model_path.exists():
        train_model(config=config, save_artifact=True)
    bundle = joblib.load(config.model_path)
    X = prepare_features(df, bundle["feature_columns"])
    return bundle["pipeline"].predict(X)


def main() -> None:
    sample_df = load_csv(DEFAULT_CONFIG.sample_input_path)
    preds = predict_from_dataframe(sample_df, DEFAULT_CONFIG)
    output = sample_df.copy()
    output["predicted_price"] = np.round(preds, 2)
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
