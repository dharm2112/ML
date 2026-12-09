"""Dataset loading utilities with explicit schema validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import PipelineConfig


def load_dataset(path: Path) -> pd.DataFrame:
    """Load a CSV dataset from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset is empty: {path}")
    return df


def split_features_target(
    df: pd.DataFrame, config: PipelineConfig, require_target: bool = True
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Validate required columns and split into features X and optional target y."""
    missing = [col for col in config.feature_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    X = df[list(config.feature_columns)].copy()
    if X.isna().any().any():
        raise ValueError("Feature matrix contains missing values.")

    if not require_target:
        return X, None

    if config.target_column not in df.columns:
        raise ValueError(f"Missing target column: '{config.target_column}'")

    y = df[config.target_column].astype(int)
    invalid_labels = set(y.unique()) - {0, 1}
    if invalid_labels:
        raise ValueError(f"Target must be binary {{0, 1}}, found: {invalid_labels}")
    return X, y
