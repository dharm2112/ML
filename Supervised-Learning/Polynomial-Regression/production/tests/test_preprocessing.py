"""Unit tests for data loading and preprocessing validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import prepare_features, prepare_training_data


def test_prepare_features_valid_and_reorders_columns() -> None:
    df = pd.DataFrame({"extra": [10, 20], "experience_years": [1, 2.5]})
    result = prepare_features(df, ["experience_years"])
    assert list(result.columns) == ["experience_years"]
    assert result["experience_years"].tolist() == [1.0, 2.5]


def test_prepare_features_rejects_empty_dataframe() -> None:
    df = pd.DataFrame(columns=["experience_years"])
    with pytest.raises(ValueError, match="must not be empty"):
        prepare_features(df, ["experience_years"])


def test_prepare_features_rejects_missing_columns() -> None:
    df = pd.DataFrame({"years": [1.0, 2.0]})
    with pytest.raises(ValueError, match="Missing required columns"):
        prepare_features(df, ["experience_years"])


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_prepare_features_rejects_non_finite(bad_value: float) -> None:
    df = pd.DataFrame({"experience_years": [1.0, bad_value]})
    with pytest.raises(ValueError, match="NaN or infinite"):
        prepare_features(df, ["experience_years"])


def test_prepare_features_rejects_non_numeric() -> None:
    df = pd.DataFrame({"experience_years": ["1.0", "two"]})
    with pytest.raises(ValueError):
        prepare_features(df, ["experience_years"])


def test_prepare_training_data_valid_and_invalid_target() -> None:
    valid_df = pd.DataFrame({"experience_years": [1.0, 2.0], "salary": [20000, 25000]})
    X, y = prepare_training_data(valid_df, ["experience_years"], "salary")
    assert X.shape == (2, 1)
    assert y.tolist() == [20000, 25000]

    bad_target_df = pd.DataFrame(
        {"experience_years": [1.0, 2.0], "salary": [20000, np.nan]}
    )
    with pytest.raises(ValueError, match="Target column"):
        prepare_training_data(bad_target_df, ["experience_years"], "salary")
