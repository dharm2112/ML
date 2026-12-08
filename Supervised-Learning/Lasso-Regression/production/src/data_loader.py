"""CSV data loading utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_csv(path: Path) -> pd.DataFrame:
    """Load a non-empty CSV file from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset file is empty: {path}")
    return df
