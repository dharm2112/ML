"""CSV loading and schema validation utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd


def load_csv(path: Path) -> pd.DataFrame:
    """Load a CSV file into a non-empty DataFrame."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Dataset file is empty: {csv_path}")
    return df


def validate_required_columns(df: pd.DataFrame, required_columns: Sequence[str]) -> None:
    """Verify all required columns are present in the DataFrame."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
