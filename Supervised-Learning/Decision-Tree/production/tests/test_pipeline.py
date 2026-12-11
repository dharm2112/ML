import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import SCHEMAS
from src.data_loader import load_dataset, validate_input
from src.evaluate import classification_metrics
from src.monitor import build_reference, drift_report
from src.predict import explain, predict
from src.preprocessing import build_pipeline
from src.train import train_model


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    path = tmp_path_factory.mktemp("artifact") / "tree.joblib"
    return train_model(path), path


def test_roundtrip_and_training_only_preprocessing(trained):
    bundle, path = trained
    X, _ = load_dataset()
    test, y = load_dataset(split="test")
    pipeline = bundle["pipeline"]
    expected = pipeline.predict(test)
    actual, elapsed = predict(test[test.columns[::-1]], path)
    np.testing.assert_array_equal(expected, actual)
    assert elapsed >= 0
    assert (actual == y).mean() > 0.65
    imputer = pipeline["preprocess"].named_transformers_["numeric"]["impute"]
    np.testing.assert_allclose(imputer.statistics_, X[SCHEMAS["loan"]["numeric"]].median())
    assert joblib.load(path)["schema"] == SCHEMAS["loan"]


def test_unknown_categories_missing_and_explanations(trained):
    bundle, path = trained
    X, _ = load_dataset(split="test")
    X = X.head(3).copy()
    X.loc[:, "employment"] = "new_category"
    X.iloc[0, 0] = np.nan
    assert len(predict(X, path)[0]) == 3
    explanations = explain(X, bundle)
    transformed = bundle["pipeline"]["preprocess"].transform(X)
    np.testing.assert_array_equal([item["leaf_id"] for item in explanations], bundle["pipeline"]["tree"].apply(transformed))
    for item in explanations:
        for rule in item["rules"]:
            assert (rule["value"] <= rule["threshold"]) == (rule["operator"] == "<=")


def test_schema_rejections():
    frame, _ = load_dataset()
    X = frame.head(2).copy()
    invalid = [X.drop(columns="income"), X.assign(extra=0), X.assign(income="100"), X.assign(income=np.inf),
               X.assign(employment=123), X.assign(employment=" "), X.iloc[:0], X.rename(columns={"debt_ratio": "income"}),
               pd.DataFrame(np.nan, index=[0], columns=X.columns)]
    for bad in invalid:
        with pytest.raises(ValueError):
            validate_input(bad, SCHEMAS["loan"])


def test_monitor_detects_shift():
    X, _ = load_dataset()
    reference = build_reference(X, SCHEMAS["loan"])
    assert drift_report(X, reference, SCHEMAS["loan"])["alerts"] == []
    changed = X.copy()
    changed["income"] += 1_000_000
    changed["employment"] = "unseen"
    changed["credit_score"] = np.nan
    report = drift_report(changed, reference, SCHEMAS["loan"])
    assert report["numeric_mean_shift_std"]["income"] > 1
    assert report["unseen_category_rate"]["employment"] == 1
    assert len(report["alerts"]) >= 3


def test_performance_metrics_one_class_batch():
    metrics = classification_metrics([0, 0], [0, 0], np.array([[0.9, 0.1], [0.8, 0.2]]))
    assert metrics["roc_auc"] is None
    assert np.isfinite(metrics["log_loss"])


def test_unseen_categories_do_not_enter_training_vocabulary():
    X, y = load_dataset()
    pipeline = build_pipeline(SCHEMAS["loan"], max_depth=2).fit(X, y)
    encoder = pipeline["preprocess"].named_transformers_["categorical"]["encode"]
    assert "only_in_future" not in encoder.categories_[0]
    new = X.head(1).assign(employment="only_in_future")
    assert np.isfinite(pipeline.predict_proba(new)).all()


def test_explanation_matches_float32_boundary():
    schema = SCHEMAS["loan"]
    X = pd.DataFrame({"income": [0., 1., 2., 3.], "debt_ratio": [0.2] * 4,
                      "credit_score": [700.] * 4, "employment": ["salaried"] * 4})
    pipeline = build_pipeline(schema, max_depth=1).fit(X, [0, 0, 1, 1])
    query = X.head(1).assign(income=1.5 + 1e-9)
    explanation = explain(query, {"pipeline": pipeline, "schema": schema})[0]
    assert explanation["rules"][0]["operator"] == "<="
    assert explanation["leaf_id"] == pipeline["tree"].apply(pipeline["preprocess"].transform(query))[0]
