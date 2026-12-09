"""Leak-free preprocessing and estimator pipeline builders."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import PipelineConfig


def build_pipeline(
    config: PipelineConfig,
    c_value: float | None = None,
    penalty: str | None = None,
) -> Pipeline:
    """Build a leak-free StandardScaler + LogisticRegression pipeline."""
    c_param = config.default_c if c_value is None else c_value
    penalty_param = config.default_penalty if penalty is None else penalty

    return Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                C=c_param,
                penalty=penalty_param,
                solver="liblinear",
                max_iter=config.max_iter,
                random_state=config.random_seed,
            ),
        ),
    ])
