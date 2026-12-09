"""Centralized configuration and logging for production Logistic Regression."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

PRODUCTION_DIR = Path(__file__).resolve().parents[1]
MODULE_DIR = PRODUCTION_DIR.parent
DATASETS_DIR = MODULE_DIR / "datasets"
OUTPUTS_DIR = MODULE_DIR / "outputs"
ARTIFACTS_DIR = PRODUCTION_DIR / "artifacts"


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration values for training, evaluation, and inference."""

    train_path: Path = DATASETS_DIR / "train.csv"
    test_path: Path = DATASETS_DIR / "test.csv"
    sample_input_path: Path = DATASETS_DIR / "sample_input.csv"
    model_path: Path = ARTIFACTS_DIR / "logistic_regression_bundle.joblib"
    metrics_output_path: Path = OUTPUTS_DIR / "metrics.json"
    predictions_output_path: Path = OUTPUTS_DIR / "expected_predictions.csv"
    feature_columns: tuple[str, ...] = (
        "study_hours",
        "assignments_completed",
        "attendance_rate",
        "practice_score",
        "sleep_hours",
    )
    target_column: str = "passed"
    default_c: float = 1.0
    default_penalty: str = "l2"
    candidate_c: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
    candidate_penalties: tuple[str, ...] = ("l1", "l2")
    classification_threshold: float = 0.5
    auto_tune: bool = True
    max_iter: int = 2000
    cv_folds: int = 5
    random_seed: int = 42


DEFAULT_CONFIG = PipelineConfig()


def get_logger(name: str) -> logging.Logger:
    """Create or return a configured logger with a consistent format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
