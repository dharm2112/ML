"""Model training, joint (alpha, l1_ratio) tuning, and artifact serialization."""

from __future__ import annotations

from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DEFAULT_CONFIG, PipelineConfig, get_logger
from src.data_loader import load_csv
from src.preprocessing import prepare_training_data

logger = get_logger(__name__)


def build_elastic_net_pipeline(
    alpha: float = 0.1,
    l1_ratio: float = 0.5,
    max_iter: int = 10000,
) -> Pipeline:
    """Create a leak-free Elastic Net pipeline with StandardScaler."""
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}.")
    if not 0.0 <= l1_ratio <= 1.0:
        raise ValueError(f"l1_ratio must be in [0, 1], got {l1_ratio}.")
    if max_iter <= 0:
        raise ValueError(f"max_iter must be > 0, got {max_iter}.")
    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=max_iter)),
    ])


def tune_elastic_net(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    candidate_alphas: Sequence[float],
    candidate_l1_ratios: Sequence[float],
    cv_folds: int,
    max_iter: int = 10000,
) -> tuple[float, float, Pipeline, float]:
    """Select the best (alpha, l1_ratio) using K-fold cross-validation."""
    if not candidate_alphas or not candidate_l1_ratios:
        raise ValueError("candidate_alphas and candidate_l1_ratios must not be empty.")
    effective_cv = min(cv_folds, len(X_train))
    if effective_cv < 2:
        raise ValueError("At least 2 training samples are required for cross-validation.")

    grid = GridSearchCV(
        estimator=build_elastic_net_pipeline(alpha=0.1, l1_ratio=0.5, max_iter=max_iter),
        param_grid={
            "regressor__alpha": list(candidate_alphas),
            "regressor__l1_ratio": list(candidate_l1_ratios),
        },
        cv=effective_cv,
        scoring="neg_mean_squared_error",
    )
    grid.fit(X_train, y_train)

    best_alpha = float(grid.best_params_["regressor__alpha"])
    best_l1_ratio = float(grid.best_params_["regressor__l1_ratio"])
    best_cv_rmse = float(np.sqrt(-grid.best_score_))
    return best_alpha, best_l1_ratio, grid.best_estimator_, best_cv_rmse


def train_model(
    config: PipelineConfig = DEFAULT_CONFIG,
    save_artifact: bool = True,
) -> dict[str, Any]:
    """Train the Elastic Net pipeline and optionally serialize it."""
    np.random.seed(config.random_seed)

    logger.info("Loading training dataset from %s", config.train_path)
    train_df = load_csv(config.train_path)
    X_train, y_train = prepare_training_data(
        train_df, config.feature_columns, config.target_column
    )

    best_cv_rmse: float | None = None
    if config.auto_tune:
        selected_alpha, selected_l1_ratio, pipeline, best_cv_rmse = tune_elastic_net(
            X_train=X_train,
            y_train=y_train,
            candidate_alphas=config.candidate_alphas,
            candidate_l1_ratios=config.candidate_l1_ratios,
            cv_folds=config.cv_folds,
            max_iter=config.max_iter,
        )
        logger.info(
            "Selected alpha=%.4f, l1_ratio=%.2f via CV (RMSE=%.4f)",
            selected_alpha,
            selected_l1_ratio,
            best_cv_rmse,
        )
    else:
        selected_alpha = config.alpha
        selected_l1_ratio = config.l1_ratio
        pipeline = build_elastic_net_pipeline(
            alpha=selected_alpha, l1_ratio=selected_l1_ratio, max_iter=config.max_iter
        )
        pipeline.fit(X_train, y_train)

    regressor: ElasticNet = pipeline.named_steps["regressor"]
    coefs = dict(zip(config.feature_columns, [float(c) for c in regressor.coef_]))
    zeroed_features = [col for col, val in coefs.items() if abs(val) < 1e-8]

    bundle: dict[str, Any] = {
        "pipeline": pipeline,
        "alpha": selected_alpha,
        "l1_ratio": selected_l1_ratio,
        "cv_rmse": best_cv_rmse,
        "feature_columns": list(config.feature_columns),
        "target_column": config.target_column,
        "coefficients": coefs,
        "zeroed_features": zeroed_features,
        "intercept": float(regressor.intercept_),
    }

    if save_artifact:
        config.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, config.model_path)
        logger.info("Saved Elastic Net model bundle to %s", config.model_path)

    return bundle


if __name__ == "__main__":
    train_model()
