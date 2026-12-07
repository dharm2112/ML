"""Unit and integration tests for Polynomial Regression models."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.evaluate import evaluate_model
from src.predict import predict_from_dataframe
from src.train import build_polynomial_pipeline, train_model

MODULE_DIR = Path(__file__).resolve().parents[2]
FROM_SCRATCH_PATH = MODULE_DIR / "from-scratch" / "polynomial_regression.py"


def _load_from_scratch_class():
    spec = importlib.util.spec_from_file_location(
        "from_scratch_polynomial_regression", FROM_SCRATCH_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PolynomialRegression


@pytest.mark.parametrize("method", ["closed_form", "gradient_descent"])
def test_from_scratch_learns_exact_quadratic(method: str) -> None:
    FromScratchPoly = _load_from_scratch_class()
    # y = 1 + x + x^2
    X = np.array([1, 2, 3, 4, 5, 6], dtype=float)
    y = np.array([3, 7, 13, 21, 31, 43], dtype=float)

    model = FromScratchPoly(
        degree=2,
        method=method,
        learning_rate=0.1,
        epochs=10000,
        scale_features=True,
    )
    model.fit(X, y)
    preds = model.predict([7.0, 8.0])

    # Expected: 1 + 7 + 49 = 57, 1 + 8 + 64 = 73
    assert np.allclose(preds, [57.0, 73.0], atol=1e-2)
    assert model.score(X, y) > 0.9999
    if method == "gradient_descent":
        assert model.loss_history_[-1] < model.loss_history_[0]


def test_from_scratch_validation_errors() -> None:
    FromScratchPoly = _load_from_scratch_class()

    with pytest.raises(ValueError, match="degree"):
        FromScratchPoly(degree=0)
    with pytest.raises(ValueError, match="learning_rate"):
        FromScratchPoly(learning_rate=-0.1)
    with pytest.raises(ValueError, match="epochs"):
        FromScratchPoly(epochs=0)
    with pytest.raises(ValueError, match="alpha"):
        FromScratchPoly(alpha=-1.0)
    with pytest.raises(ValueError, match="method"):
        FromScratchPoly(method="invalid")  # type: ignore[arg-type]

    model = FromScratchPoly(degree=2)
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
    model_path = tmp_path / "poly_bundle.joblib"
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
    assert bundle["degree"] == 2

    metrics = evaluate_model(config=test_config, write_outputs=True)
    assert metrics_path.exists()
    assert preds_path.exists()
    assert metrics["degree"] == 2
    assert metrics["R2"] > 0.999

    sample_df = pd.DataFrame({"experience_years": [1.0, 3.0, 5.0]})
    preds = predict_from_dataframe(sample_df, model_path=model_path)
    assert preds.shape == (3,)
    # Underlying curve: 20000, 40000, 100000 (within ~1500 due to noise + alpha)
    assert np.allclose(preds, [20000.0, 40000.0, 100000.0], atol=1500.0)


def test_production_reproducibility(tmp_path: Path) -> None:
    cfg1 = PipelineConfig(model_path=tmp_path / "m1.joblib")
    cfg2 = PipelineConfig(model_path=tmp_path / "m2.joblib")

    b1 = train_model(config=cfg1, save_artifact=True)
    b2 = train_model(config=cfg2, save_artifact=True)

    test_df = pd.DataFrame({"experience_years": [2.5, 6.5]})
    p1 = predict_from_dataframe(test_df, model_path=cfg1.model_path)
    p2 = predict_from_dataframe(test_df, model_path=cfg2.model_path)

    assert b1["degree"] == b2["degree"]
    assert np.allclose(p1, p2)


def test_build_pipeline_validation() -> None:
    with pytest.raises(ValueError, match="degree"):
        build_polynomial_pipeline(degree=0)
    with pytest.raises(ValueError, match="alpha"):
        build_polynomial_pipeline(degree=2, alpha=-0.5)


def test_production_predict_missing_model_raises(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.joblib"
    with pytest.raises(FileNotFoundError):
        predict_from_dataframe(
            pd.DataFrame({"experience_years": [1.0]}), model_path=missing_path
        )
