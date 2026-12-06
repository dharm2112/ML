"""Data loading and schema validation utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd


def load_csv(file_path: Path) -> pd.DataFrame:
    """Load a CSV file and verify it exists and is non-empty."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset file is empty: {path}")

    return df


def validate_required_columns(
    df: pd.DataFrame, required_columns: Sequence[str]
) -> None:
    """Ensure all required columns are present in the DataFrame."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
