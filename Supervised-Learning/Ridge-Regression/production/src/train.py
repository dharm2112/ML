"""Model training, cross-validated alpha tuning, and artifact serialization."""

from __future__ import annotations

from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DEFAULT_CONFIG, PipelineConfig, get_logger
from src.data_loader import load_csv
from src.preprocessing import prepare_training_data

logger = get_logger(__name__)


def build_ridge_pipeline(alpha: float = 1.0) -> Pipeline:
    """Create a leak-free Ridge Regression pipeline with StandardScaler."""
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}.")
    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", Ridge(alpha=alpha)),
    ])


def tune_ridge_alpha(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    candidate_alphas: Sequence[float],
    cv_folds: int,
) -> tuple[float, Pipeline, dict[float, float]]:
    """Select the best alpha using K-fold cross-validation."""
    if not candidate_alphas:
        raise ValueError("candidate_alphas must not be empty.")
    effective_cv = min(cv_folds, len(X_train))
    if effective_cv < 2:
        raise ValueError("At least 2 training samples are required for cross-validation.")

    grid = GridSearchCV(
        estimator=build_ridge_pipeline(alpha=1.0),
        param_grid={"regressor__alpha": list(candidate_alphas)},
        cv=effective_cv,
        scoring="neg_mean_squared_error",
    )
    grid.fit(X_train, y_train)

    cv_rmse_by_alpha = {
        float(a): float(np.sqrt(-score))
        for a, score in zip(candidate_alphas, grid.cv_results_["mean_test_score"])
    }
    best_alpha = float(grid.best_params_["regressor__alpha"])
    return best_alpha, grid.best_estimator_, cv_rmse_by_alpha


def train_model(
    config: PipelineConfig = DEFAULT_CONFIG,
    save_artifact: bool = True,
) -> dict[str, Any]:
    """Train the Ridge Regression pipeline and optionally serialize it."""
    np.random.seed(config.random_seed)

    logger.info("Loading training dataset from %s", config.train_path)
    train_df = load_csv(config.train_path)
    X_train, y_train = prepare_training_data(
        train_df, config.feature_columns, config.target_column
    )

    cv_scores: dict[float, float] = {}
    if config.auto_tune_alpha:
        selected_alpha, pipeline, cv_scores = tune_ridge_alpha(
            X_train=X_train,
            y_train=y_train,
            candidate_alphas=config.candidate_alphas,
            cv_folds=config.cv_folds,
        )
        logger.info("Selected alpha=%.4f via CV", selected_alpha)
    else:
        selected_alpha = config.alpha
        pipeline = build_ridge_pipeline(alpha=selected_alpha)
        pipeline.fit(X_train, y_train)

    regressor: Ridge = pipeline.named_steps["regressor"]
    bundle: dict[str, Any] = {
        "pipeline": pipeline,
        "alpha": selected_alpha,
        "feature_columns": list(config.feature_columns),
        "target_column": config.target_column,
        "cv_rmse_by_alpha": cv_scores,
        "coefficients": dict(
            zip(config.feature_columns, [float(c) for c in regressor.coef_])
        ),
        "intercept": float(regressor.intercept_),
    }

    if save_artifact:
        config.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, config.model_path)
        logger.info("Saved Ridge model bundle to %s", config.model_path)

    return bundle


if __name__ == "__main__":
    train_model()
