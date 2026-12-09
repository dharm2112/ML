"""Inference script for predicting pass probabilities and classes on new inputs."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from .config import DEFAULT_CONFIG, PipelineConfig, get_logger
from .data_loader import load_dataset, split_features_target

logger = get_logger(__name__)


def predict_from_dataframe(
    df: pd.DataFrame, config: PipelineConfig = DEFAULT_CONFIG
) -> pd.DataFrame:
    """Run inference on an input DataFrame using the saved model bundle."""
    if not config.model_path.exists():
        raise FileNotFoundError(
            f"Model bundle not found at {config.model_path}. Run 'python -m src.train' first."
        )

    bundle = joblib.load(config.model_path)
    pipeline = bundle["pipeline"]
    threshold = float(bundle.get("threshold", config.classification_threshold))

    X, _ = split_features_target(df, config, require_target=False)
    y_prob = pipeline.predict_proba(X)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    result = df.copy()
    result["predicted_prob"] = np.round(y_prob, 4)
    result["predicted_class"] = y_pred
    return result


def main() -> None:
    sample_df = load_dataset(DEFAULT_CONFIG.sample_input_path)
    preds = predict_from_dataframe(sample_df, DEFAULT_CONFIG)
    logger.info("Sample predictions:\n%s", preds.to_string(index=False))


if __name__ == "__main__":
    main()
