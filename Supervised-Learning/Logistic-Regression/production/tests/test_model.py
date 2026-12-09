"""Integration tests for training, evaluation, and inference."""

from dataclasses import replace
from pathlib import Path

from src.config import DEFAULT_CONFIG
from src.data_loader import load_dataset
from src.evaluate import evaluate_model
from src.predict import predict_from_dataframe
from src.train import train_model


def test_train_evaluate_predict_end_to_end(tmp_path: Path) -> None:
    cfg = replace(
        DEFAULT_CONFIG,
        model_path=tmp_path / "bundle.joblib",
        metrics_output_path=tmp_path / "metrics.json",
        predictions_output_path=tmp_path / "predictions.csv",
        auto_tune=False,
    )

    bundle = train_model(cfg)
    assert cfg.model_path.exists()
    assert "pipeline" in bundle

    metrics = evaluate_model(cfg)
    assert cfg.metrics_output_path.exists()
    assert cfg.predictions_output_path.exists()
    assert 0.70 <= metrics["accuracy"] <= 1.0
    assert 0.70 <= metrics["roc_auc"] <= 1.0
    assert metrics["log_loss"] < 0.7

    sample_df = load_dataset(cfg.sample_input_path)
    preds = predict_from_dataframe(sample_df, cfg)
    assert "predicted_prob" in preds.columns
    assert "predicted_class" in preds.columns
    assert ((preds["predicted_prob"] >= 0.0) & (preds["predicted_prob"] <= 1.0)).all()
    assert set(preds["predicted_class"].unique()).issubset({0, 1})
