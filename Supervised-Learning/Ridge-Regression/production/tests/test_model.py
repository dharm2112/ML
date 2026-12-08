"""Unit and integration tests for Ridge Regression models."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.data_loader import load_csv
from src.evaluate import evaluate_model
from src.predict import predict_from_dataframe
from src.train import build_ridge_pipeline, train_model

MODULE_DIR = Path(__file__).resolve().parents[2]
FROM_SCRATCH_PATH = MODULE_DIR / "from-scratch" / "ridge_regression.py"


def _load_from_scratch_class():
    spec = importlib.util.spec_from_file_location(
        "from_scratch_ridge_regression", FROM_SCRATCH_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RidgeRegressionFromScratch


@pytest.mark.parametrize("method", ["closed_form", "gradient_descent"])
def test_from_scratch_learns_linear_relationship(method: str) -> None:
    RidgeScratch = _load_from_scratch_class()
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    y = 5.0 + 3.0 * X[:, 0] - 2.0 * X[:, 1]

    model = RidgeScratch(alpha=0.001, method=method, learning_rate=0.05, epochs=3000)
    model.fit(X, y)
    preds = model.predict(X)

    assert np.allclose(preds, y, atol=0.1)
    assert model.score(X, y) > 0.999
    if method == "gradient_descent":
        assert model.loss_history_[-1] < model.loss_history_[0]


def test_from_scratch_shrinks_weights_as_alpha_increases() -> None:
    RidgeScratch = _load_from_scratch_class()
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 3))
    y = 2.0 + 4.0 * X[:, 0] + 3.0 * X[:, 1] + 0.5 * X[:, 2]

    low_alpha = RidgeScratch(alpha=0.01, method="closed_form").fit(X, y)
    high_alpha = RidgeScratch(alpha=100.0, method="closed_form").fit(X, y)

    assert np.linalg.norm(high_alpha.coef_) < np.linalg.norm(low_alpha.coef_)


def test_from_scratch_validation_errors() -> None:
    RidgeScratch = _load_from_scratch_class()
    with pytest.raises(ValueError, match="alpha"):
        RidgeScratch(alpha=-1.0)
    with pytest.raises(ValueError, match="method"):
        RidgeScratch(method="invalid")  # type: ignore[arg-type]

    model = RidgeScratch()
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict([[1.0, 2.0]])


def test_build_ridge_pipeline_rejects_negative_alpha() -> None:
    with pytest.raises(ValueError, match="alpha"):
        build_ridge_pipeline(alpha=-0.5)


def test_production_train_evaluate_and_predict_end_to_end(tmp_path: Path) -> None:
    test_config = PipelineConfig(
        train_path=DEFAULT_CONFIG.train_path,
        test_path=DEFAULT_CONFIG.test_path,
        sample_input_path=DEFAULT_CONFIG.sample_input_path,
        model_path=tmp_path / "ridge_bundle.joblib",
        metrics_output_path=tmp_path / "metrics.json",
        predictions_output_path=tmp_path / "predictions.csv",
    )

    bundle = train_model(config=test_config, save_artifact=True)
    assert test_config.model_path.exists()
    assert bundle["alpha"] in test_config.candidate_alphas

    metrics = evaluate_model(config=test_config, write_outputs=True)
    assert metrics["r2"] > 0.90
    assert test_config.metrics_output_path.exists()
    assert test_config.predictions_output_path.exists()

    sample_df = load_csv(test_config.sample_input_path)
    preds = predict_from_dataframe(sample_df, config=test_config)
    assert len(preds) == len(sample_df)
    assert np.all(np.isfinite(preds))
