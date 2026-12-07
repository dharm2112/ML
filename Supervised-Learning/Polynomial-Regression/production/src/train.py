"""Model training, cross-validated degree selection, and artifact serialization."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.config import DEFAULT_CONFIG, PipelineConfig, get_logger
from src.data_loader import load_csv
from src.preprocessing import prepare_training_data

logger = get_logger(__name__)


def build_polynomial_pipeline(
    degree: int,
    alpha: float = 0.01,
    include_bias: bool = False,
) -> Pipeline:
    """Create a leak-free Polynomial Regression pipeline with scaling and Ridge."""
    if degree < 1:
        raise ValueError(f"degree must be >= 1, got {degree}.")
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}.")

    return Pipeline(
        [
            ("poly", PolynomialFeatures(degree=degree, include_bias=include_bias)),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ]
    )


def select_best_degree(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    candidate_degrees: Sequence[int],
    alpha: float,
    cv_folds: int,
    include_bias: bool = False,
) -> tuple[int, dict[int, float]]:
    """Select the polynomial degree with lowest K-fold cross-validation RMSE."""
    if not candidate_degrees:
        raise ValueError("candidate_degrees must not be empty.")

    effective_cv = min(cv_folds, len(X_train))
    if effective_cv < 2:
        raise ValueError("At least 2 training samples are required for cross-validation.")

    cv_rmse_by_degree: dict[int, float] = {}
    best_degree = candidate_degrees[0]
    best_rmse = float("inf")

    for degree in candidate_degrees:
        pipe = build_polynomial_pipeline(
            degree=degree, alpha=alpha, include_bias=include_bias
        )
        neg_mse = cross_val_score(
            pipe, X_train, y_train, cv=effective_cv, scoring="neg_mean_squared_error"
        )
        rmse = float(np.sqrt(-np.mean(neg_mse)))
        cv_rmse_by_degree[int(degree)] = rmse
        if rmse < best_rmse:
            best_rmse = rmse
            best_degree = int(degree)

    return best_degree, cv_rmse_by_degree


def train_model(
    config: PipelineConfig = DEFAULT_CONFIG,
    save_artifact: bool = True,
) -> dict[str, Any]:
    """Train the Polynomial Regression pipeline and optionally serialize it."""
    np.random.seed(config.random_seed)

    logger.info("Loading training dataset from %s", config.train_path)
    train_df = load_csv(config.train_path)

    X_train, y_train = prepare_training_data(
        train_df, config.feature_columns, config.target_column
    )

    cv_scores: dict[int, float] = {}
    if config.auto_select_degree:
        selected_degree, cv_scores = select_best_degree(
            X_train=X_train,
            y_train=y_train,
            candidate_degrees=config.candidate_degrees,
            alpha=config.ridge_alpha,
            cv_folds=config.cv_folds,
            include_bias=config.include_bias,
        )
        logger.info("CV RMSE by degree: %s | selected=%d", cv_scores, selected_degree)
    else:
        selected_degree = config.degree

    pipeline = build_polynomial_pipeline(
        degree=selected_degree,
        alpha=config.ridge_alpha,
        include_bias=config.include_bias,
    )
    pipeline.fit(X_train, y_train)

    bundle: dict[str, Any] = {
        "model": pipeline,
        "degree": selected_degree,
        "ridge_alpha": config.ridge_alpha,
        "cv_rmse_by_degree": cv_scores,
        "feature_columns": list(config.feature_columns),
        "target_column": config.target_column,
        "random_seed": config.random_seed,
    }

    if save_artifact:
        model_path = Path(config.model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, model_path)
        logger.info("Saved trained model bundle to %s", model_path)

    ridge_step: Ridge = pipeline.named_steps["ridge"]
    logger.info(
        "Training complete | degree=%d | coef=%s | intercept=%.6f",
        selected_degree,
        ridge_step.coef_.tolist(),
        float(ridge_step.intercept_),
    )
    return bundle


if __name__ == "__main__":
    train_model()
