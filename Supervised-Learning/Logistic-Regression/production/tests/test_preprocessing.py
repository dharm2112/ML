"""Unit tests for data validation and preprocessing pipeline."""

import pandas as pd
import pytest

from src.config import DEFAULT_CONFIG
from src.data_loader import split_features_target
from src.preprocessing import build_pipeline


def test_split_features_target_valid() -> None:
    df = pd.DataFrame({
        "study_hours": [2.0, 6.0],
        "assignments_completed": [2, 8],
        "attendance_rate": [60.0, 95.0],
        "practice_score": [40.0, 88.0],
        "sleep_hours": [6.5, 7.5],
        "passed": [0, 1],
    })
    X, y = split_features_target(df, DEFAULT_CONFIG, require_target=True)
    assert list(X.columns) == list(DEFAULT_CONFIG.feature_columns)
    assert y is not None
    assert list(y) == [0, 1]


def test_split_features_target_missing_column_raises() -> None:
    df = pd.DataFrame({"study_hours": [2.0], "passed": [0]})
    with pytest.raises(ValueError, match="Missing required feature columns"):
        split_features_target(df, DEFAULT_CONFIG, require_target=True)


def test_split_features_target_invalid_label_raises() -> None:
    df = pd.DataFrame({
        "study_hours": [2.0],
        "assignments_completed": [2],
        "attendance_rate": [60.0],
        "practice_score": [40.0],
        "sleep_hours": [6.5],
        "passed": [2],
    })
    with pytest.raises(ValueError, match="Target must be binary"):
        split_features_target(df, DEFAULT_CONFIG, require_target=True)


def test_build_pipeline_steps() -> None:
    pipe = build_pipeline(DEFAULT_CONFIG, c_value=0.5, penalty="l2")
    assert list(pipe.named_steps.keys()) == ["scaler", "classifier"]
    assert pipe.named_steps["classifier"].C == 0.5
    assert pipe.named_steps["classifier"].penalty == "l2"
