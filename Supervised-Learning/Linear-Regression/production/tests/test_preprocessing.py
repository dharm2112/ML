"""Unit tests for data loading and preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import prepare_features, prepare_training_data


def test_prepare_features_valid_and_reorders_columns() -> None:
    df = pd.DataFrame({"extra": [99, 100], "study_hours": [2.0, 5.0]})
    features = prepare_features(df, ["study_hours"])

    assert list(features.columns) == ["study_hours"]
    assert features.shape == (2, 1)
    assert np.allclose(features["study_hours"].to_numpy(), [2.0, 5.0])


def test_prepare_features_empty_dataframe_raises() -> None:
    df = pd.DataFrame(columns=["study_hours"])
    with pytest.raises(ValueError, match="empty"):
        prepare_features(df, ["study_hours"])


def test_prepare_features_missing_column_raises() -> None:
    df = pd.DataFrame({"wrong_col": [1.0, 2.0]})
    with pytest.raises(ValueError, match="Missing required columns"):
        prepare_features(df, ["study_hours"])


def test_prepare_features_nan_raises() -> None:
    df = pd.DataFrame({"study_hours": [1.0, np.nan, 3.0]})
    with pytest.raises(ValueError, match="NaN or infinite"):
        prepare_features(df, ["study_hours"])


def test_prepare_features_inf_raises() -> None:
    df = pd.DataFrame({"study_hours": [1.0, np.inf]})
    with pytest.raises(ValueError, match="NaN or infinite"):
        prepare_features(df, ["study_hours"])


def test_prepare_training_data_valid() -> None:
    df = pd.DataFrame({"study_hours": [1.0, 2.0], "exam_score": [30.0, 40.0]})
    X, y = prepare_training_data(df, ["study_hours"], "exam_score")

    assert X.shape == (2, 1)
    assert y.shape == (2,)
    assert np.allclose(y.to_numpy(), [30.0, 40.0])


def test_prepare_training_data_nan_target_raises() -> None:
    df = pd.DataFrame({"study_hours": [1.0, 2.0], "exam_score": [30.0, np.nan]})
    with pytest.raises(ValueError, match="NaN or infinite"):
        prepare_training_data(df, ["study_hours"], "exam_score")


def test_prepare_features_non_numeric_raises() -> None:
    df = pd.DataFrame({"study_hours": ["abc", "2.0"]})
    with pytest.raises(ValueError):
        prepare_features(df, ["study_hours"])
