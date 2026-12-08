"""Model training, cross-validated alpha tuning, and artifact serialization."""

from __future__ import annotations

from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DEFAULT_CONFIG, PipelineConfig, get_logger
from src.data_loader import load_csv
from src.preprocessing import prepare_training_data

logger = get_logger(__name__)


def build_lasso_pipeline(alpha: float = 0.1, max_iter: int = 10000) -> Pipeline:
    """Create a leak-free Lasso Regression pipeline with StandardScaler."""
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}.")
    if max_iter <= 0:
        raise ValueError(f"max_iter must be > 0, got {max_iter}.")
    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", Lasso(alpha=alpha, max_iter=max_iter)),
    ])


def tune_lasso_alpha(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    candidate_alphas: Sequence[float],
    cv_folds: int,
    max_iter: int = 10000,
) -> tuple[float, Pipeline, dict[float, float]]:
    """Select the best alpha using K-fold cross-validation."""
    if not candidate_alphas:
        raise ValueError("candidate_alphas must not be empty.")
    effective_cv = min(cv_folds, len(X_train))
    if effective_cv < 2:
        raise ValueError("At least 2 training samples are required for cross-validation.")

    grid = GridSearchCV(
        estimator=build_lasso_pipeline(alpha=0.1, max_iter=max_iter),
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
    """Train the Lasso Regression pipeline and optionally serialize it."""
    np.random.seed(config.random_seed)

    logger.info("Loading training dataset from %s", config.train_path)
    train_df = load_csv(config.train_path)
    X_train, y_train = prepare_training_data(
        train_df, config.feature_columns, config.target_column
    )

    cv_scores: dict[float, float] = {}
    if config.auto_tune_alpha:
        selected_alpha, pipeline, cv_scores = tune_lasso_alpha(
            X_train=X_train,
            y_train=y_train,
            candidate_alphas=config.candidate_alphas,
            cv_folds=config.cv_folds,
            max_iter=config.max_iter,
        )
        logger.info("Selected alpha=%.4f via CV", selected_alpha)
    else:
        selected_alpha = config.alpha
        pipeline = build_lasso_pipeline(alpha=selected_alpha, max_iter=config.max_iter)
        pipeline.fit(X_train, y_train)

    regressor: Lasso = pipeline.named_steps["regressor"]
    coefs = dict(zip(config.feature_columns, [float(c) for c in regressor.coef_]))
    zeroed_features = [col for col, val in coefs.items() if abs(val) < 1e-8]

    bundle: dict[str, Any] = {
        "pipeline": pipeline,
        "alpha": selected_alpha,
        "feature_columns": list(config.feature_columns),
        "target_column": config.target_column,
        "cv_rmse_by_alpha": cv_scores,
        "coefficients": coefs,
        "zeroed_features": zeroed_features,
        "intercept": float(regressor.intercept_),
    }

    if save_artifact:
        config.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, config.model_path)
        logger.info("Saved Lasso model bundle to %s", config.model_path)

    return bundle


if __name__ == "__main__":
    train_model()
