"""Unit and integration tests for Elastic Net models."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.data_loader import load_csv
from src.evaluate import evaluate_model
from src.predict import predict_from_dataframe
from src.train import build_elastic_net_pipeline, train_model

MODULE_DIR = Path(__file__).resolve().parents[2]
FROM_SCRATCH_PATH = MODULE_DIR / "from-scratch" / "elastic_net.py"


def _load_from_scratch_class():
    spec = importlib.util.spec_from_file_location(
        "from_scratch_elastic_net", FROM_SCRATCH_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ElasticNetFromScratch


def test_from_scratch_learns_and_drops_noise() -> None:
    ElasticScratch = _load_from_scratch_class()
    rng = np.random.default_rng(42)
    X = rng.normal(size=(100, 4))
    y = 4.0 + 5.0 * X[:, 0] - 3.0 * X[:, 1]

    model = ElasticScratch(alpha=0.2, l1_ratio=0.8, max_iter=2000)
    model.fit(X, y)

    assert model.score(X, y) > 0.96
    assert abs(model.coef_[2]) < 1e-6
    assert abs(model.coef_[3]) < 1e-6
    assert model.loss_history_[-1] <= model.loss_history_[0]


def test_from_scratch_validation_errors() -> None:
    ElasticScratch = _load_from_scratch_class()
    with pytest.raises(ValueError, match="alpha"):
        ElasticScratch(alpha=-1.0)
    with pytest.raises(ValueError, match="l1_ratio"):
        ElasticScratch(l1_ratio=1.5)

    model = ElasticScratch()
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict([[1.0, 2.0]])


def test_build_elastic_net_pipeline_validation() -> None:
    with pytest.raises(ValueError, match="alpha"):
        build_elastic_net_pipeline(alpha=-0.1)
    with pytest.raises(ValueError, match="l1_ratio"):
        build_elastic_net_pipeline(l1_ratio=-0.2)


def test_production_train_evaluate_and_predict_end_to_end(tmp_path: Path) -> None:
    test_config = PipelineConfig(
        train_path=DEFAULT_CONFIG.train_path,
        test_path=DEFAULT_CONFIG.test_path,
        sample_input_path=DEFAULT_CONFIG.sample_input_path,
        model_path=tmp_path / "elastic_net_bundle.joblib",
        metrics_output_path=tmp_path / "metrics.json",
        predictions_output_path=tmp_path / "predictions.csv",
    )

    bundle = train_model(config=test_config, save_artifact=True)
    assert test_config.model_path.exists()
    assert bundle["alpha"] in test_config.candidate_alphas
    assert bundle["l1_ratio"] in test_config.candidate_l1_ratios

    metrics = evaluate_model(config=test_config, write_outputs=True)
    assert metrics["r2"] > 0.90
    assert test_config.metrics_output_path.exists()
    assert test_config.predictions_output_path.exists()

    sample_df = load_csv(test_config.sample_input_path)
    preds = predict_from_dataframe(sample_df, config=test_config)
    assert len(preds) == len(sample_df)
    assert np.all(np.isfinite(preds))
