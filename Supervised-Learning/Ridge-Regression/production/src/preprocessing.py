"""Schema validation and feature/target preparation."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def validate_columns(df: pd.DataFrame, required_columns: Sequence[str]) -> None:
    """Ensure all required columns are present in the DataFrame."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def prepare_features(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    """Validate and extract numeric feature columns."""
    validate_columns(df, feature_columns)
    X = df[list(feature_columns)].copy()
    for col in feature_columns:
        X[col] = pd.to_numeric(X[col], errors="raise")
    if X.isnull().any().any() or not np.all(np.isfinite(X.to_numpy(dtype=float))):
        raise ValueError("Feature columns must contain only finite non-null values.")
    return X


def prepare_training_data(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    target_column: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Validate and split a DataFrame into features X and target y."""
    X = prepare_features(df, feature_columns)
    validate_columns(df, [target_column])
    y = pd.to_numeric(df[target_column], errors="raise")
    if y.isnull().any() or not np.all(np.isfinite(y.to_numpy(dtype=float))):
        raise ValueError("Target column must contain only finite non-null values.")
    return X, y
