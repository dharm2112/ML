"""Tests for data preprocessing and schema validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import DEFAULT_CONFIG
from src.preprocessing import prepare_features, prepare_training_data


def test_prepare_features_valid() -> None:
    df = pd.DataFrame({
        "area": [1200, 1800],
        "bedrooms": [2, 3],
        "age": [10, 5],
        "bathrooms": [2, 2],
        "location_score": [7.5, 8.2],
        "decorative_index": [40.0, 55.0],
    })
    X = prepare_features(df, DEFAULT_CONFIG.feature_columns)
    assert list(X.columns) == list(DEFAULT_CONFIG.feature_columns)
    assert len(X) == 2


def test_prepare_features_missing_column_raises() -> None:
    df = pd.DataFrame({"area": [1200]})
    with pytest.raises(ValueError, match="Missing required columns"):
        prepare_features(df, DEFAULT_CONFIG.feature_columns)


def test_prepare_training_data_nan_raises() -> None:
    df = pd.DataFrame({
        "area": [1200, np.nan],
        "bedrooms": [2, 3],
        "age": [10, 5],
        "bathrooms": [2, 2],
        "location_score": [7.5, 8.2],
        "decorative_index": [40.0, 55.0],
        "price": [50.0, 70.0],
    })
    with pytest.raises(ValueError, match="finite"):
        prepare_training_data(df, DEFAULT_CONFIG.feature_columns, "price")
