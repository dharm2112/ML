"""Unit and integration tests for Linear Regression models."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.evaluate import evaluate_model
from src.predict import predict_from_dataframe
from src.train import train_model

MODULE_DIR = Path(__file__).resolve().parents[2]
FROM_SCRATCH_PATH = MODULE_DIR / "from-scratch" / "linear_regression.py"


def _load_from_scratch_class():
    spec = importlib.util.spec_from_file_location(
        "from_scratch_linear_regression", FROM_SCRATCH_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LinearRegression


def test_from_scratch_learns_exact_linear_relationship() -> None:
    FromScratchLR = _load_from_scratch_class()
    X = np.array([1, 2, 3, 4, 5, 6, 7], dtype=float)
    y = np.array([30, 40, 50, 60, 70, 80, 90], dtype=float)

    model = FromScratchLR(learning_rate=0.01, epochs=10000)
    model.fit(X, y)
    preds = model.predict([2.5, 5.5, 8.0])

    assert np.isclose(model.slope, 10.0, atol=1e-4)
    assert np.isclose(model.intercept, 20.0, atol=1e-4)
    assert np.allclose(preds, [45.0, 75.0, 100.0], atol=1e-3)
    assert model.loss_history_[-1] < model.loss_history_[0]


def test_from_scratch_validation_errors() -> None:
    FromScratchLR = _load_from_scratch_class()
    model = FromScratchLR()

    with pytest.raises(RuntimeError, match="fitted"):
        model.predict([1.0, 2.0])

    with pytest.raises(ValueError, match="not be empty"):
        model.fit([], [])

    with pytest.raises(ValueError, match="equal, non-zero"):
        model.fit([1.0, 2.0], [10.0])

    with pytest.raises(ValueError, match="finite"):
        model.fit([1.0, np.nan], [10.0, 20.0])

    with pytest.raises(ValueError, match="1D or a single-column 2D"):
        model.fit(np.ones((3, 2)), [1.0, 2.0, 3.0])


def test_production_train_evaluate_and_predict_end_to_end(tmp_path: Path) -> None:
    model_path = tmp_path / "model_bundle.joblib"
    metrics_path = tmp_path / "metrics.json"
    preds_path = tmp_path / "predictions.csv"

    test_config = PipelineConfig(
        train_path=DEFAULT_CONFIG.train_path,
        test_path=DEFAULT_CONFIG.test_path,
        sample_input_path=DEFAULT_CONFIG.sample_input_path,
        model_path=model_path,
        metrics_output_path=metrics_path,
        predictions_output_path=preds_path,
    )

    bundle = train_model(config=test_config, save_artifact=True)
    assert model_path.exists()
    assert np.isclose(bundle["model"].coef_[0], 10.0)
    assert np.isclose(bundle["model"].intercept_, 20.0)

    metrics = evaluate_model(config=test_config, write_outputs=True)
    assert metrics_path.exists()
    assert preds_path.exists()
    assert np.isclose(metrics["MAE"], 0.0)
    assert np.isclose(metrics["MSE"], 0.0)
    assert np.isclose(metrics["RMSE"], 0.0)
    assert np.isclose(metrics["R2"], 1.0)

    sample_df = pd.DataFrame({"study_hours": [2.5, 5.5, 8.0]})
    preds = predict_from_dataframe(sample_df, model_path=model_path)
    assert preds.shape == (3,)
    assert np.allclose(preds, [45.0, 75.0, 100.0])


def test_production_reproducibility(tmp_path: Path) -> None:
    cfg1 = PipelineConfig(model_path=tmp_path / "m1.joblib")
    cfg2 = PipelineConfig(model_path=tmp_path / "m2.joblib")

    b1 = train_model(config=cfg1, save_artifact=True)
    b2 = train_model(config=cfg2, save_artifact=True)

    test_df = pd.DataFrame({"study_hours": [3.5, 7.5]})
    p1 = predict_from_dataframe(test_df, model_path=cfg1.model_path)
    p2 = predict_from_dataframe(test_df, model_path=cfg2.model_path)

    assert np.isclose(b1["model"].coef_[0], b2["model"].coef_[0])
    assert np.allclose(p1, p2)


def test_production_predict_missing_model_raises(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.joblib"
    with pytest.raises(FileNotFoundError):
        predict_from_dataframe(pd.DataFrame({"study_hours": [1.0]}), model_path=missing_path)
