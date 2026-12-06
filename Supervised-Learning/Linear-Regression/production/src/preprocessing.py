"""Feature and target preprocessing with strict validation."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from src.data_loader import validate_required_columns


def prepare_features(
    df: pd.DataFrame, feature_columns: Sequence[str]
) -> pd.DataFrame:
    """Validate, order, and cast feature columns for training or inference.

    Enforces consistent column order between training and prediction.
    """
    if df.empty:
        raise ValueError("Input DataFrame must not be empty.")

    validate_required_columns(df, feature_columns)

    features = df.loc[:, list(feature_columns)].copy()
    for col in feature_columns:
        features[col] = pd.to_numeric(features[col], errors="raise")

    if not np.all(np.isfinite(features.to_numpy(dtype=float))):
        raise ValueError("Feature columns must not contain NaN or infinite values.")

    return features


def prepare_training_data(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    target_column: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare validated feature matrix X and target vector y."""
    validate_required_columns(df, [*feature_columns, target_column])
    X = prepare_features(df, feature_columns)

    y = pd.to_numeric(df[target_column], errors="raise").copy()
    if not np.all(np.isfinite(y.to_numpy(dtype=float))):
        raise ValueError("Target column must not contain NaN or infinite values.")

    return X, y
