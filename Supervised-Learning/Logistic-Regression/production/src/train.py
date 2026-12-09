"""Training script for production Logistic Regression with optional GridSearchCV."""

from __future__ import annotations

import joblib
from sklearn.model_selection import GridSearchCV

from .config import DEFAULT_CONFIG, PipelineConfig, get_logger
from .data_loader import load_dataset, split_features_target
from .preprocessing import build_pipeline

logger = get_logger(__name__)


def train_model(config: PipelineConfig = DEFAULT_CONFIG) -> dict[str, object]:
    """Train Logistic Regression pipeline and persist serialized bundle."""
    train_df = load_dataset(config.train_path)
    X_train, y_train = split_features_target(train_df, config, require_target=True)

    base_pipe = build_pipeline(config)

    if config.auto_tune:
        param_grid = {
            "classifier__C": list(config.candidate_c),
            "classifier__penalty": list(config.candidate_penalties),
        }
        search = GridSearchCV(
            base_pipe,
            param_grid=param_grid,
            cv=config.cv_folds,
            scoring="neg_log_loss",
            n_jobs=1,
        )
        search.fit(X_train, y_train)
        best_pipeline = search.best_estimator_
        best_params = search.best_params_
        best_cv_log_loss = float(-search.best_score_)
    else:
        best_pipeline = base_pipe.fit(X_train, y_train)
        best_params = {
            "classifier__C": config.default_c,
            "classifier__penalty": config.default_penalty,
        }
        best_cv_log_loss = None

    bundle = {
        "pipeline": best_pipeline,
        "feature_columns": list(config.feature_columns),
        "target_column": config.target_column,
        "threshold": config.classification_threshold,
        "best_params": best_params,
        "best_cv_log_loss": best_cv_log_loss,
    }

    config.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, config.model_path)
    logger.info("Saved model bundle to %s (params=%s)", config.model_path, best_params)
    return bundle


def main() -> None:
    train_model(DEFAULT_CONFIG)


if __name__ == "__main__":
    main()
