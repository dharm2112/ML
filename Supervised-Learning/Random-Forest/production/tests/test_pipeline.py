import json
import numpy as np
import pandas as pd
import pytest
from src.config import SCHEMAS
from src.data_loader import load_dataset, validate_input
from src.train import train_model
from src.predict import load_model, predict
from src.explain import exact_shap
from src.monitor import build_reference, drift_report


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "forest.joblib"
    return train_model(path), path


def test_roundtrip_metadata_and_train_only_imputer(trained):
    bundle, path = trained
    X, y = load_dataset(split="test")
    restored = load_model(path)
    np.testing.assert_array_equal(predict(X, bundle), predict(X[X.columns[::-1]], restored))
    assert (predict(X, restored) == y).mean() > 0.65
    metadata = json.loads(path.with_suffix(".metadata.json").read_text())
    assert len(metadata["training_sha256"]) == 64
    training, _ = load_dataset()
    imputer = bundle["pipeline"]["preprocess"].named_transformers_["numeric"]["impute"]
    np.testing.assert_allclose(imputer.statistics_, training[SCHEMAS["loan"]["numeric"]].median())


def test_unknown_categories_missing_and_invalid_schema(trained):
    bundle, _ = trained
    X, _ = load_dataset(split="test")
    new = X.head(2).assign(employment="unseen")
    new.iloc[0, 0] = np.nan
    assert len(predict(new, bundle)) == 2
    for bad in [new.drop(columns="income"), new.assign(extra=1), new.assign(income="10"), new.assign(income=np.inf), new.assign(employment=12), new.iloc[:0], new.rename(columns={"debt_ratio": "income"}), pd.DataFrame(np.nan, index=[0], columns=new.columns)]:
        with pytest.raises(ValueError):
            validate_input(bad, bundle["schema"])


def test_shap_additivity_and_saved_background(trained):
    bundle, _ = trained
    X, _ = load_dataset(split="test")
    result = exact_shap(X.head(1), bundle)[0]
    expected = bundle["pipeline"].predict_proba(X.head(1))[0, 1]
    assert result["base_probability"] + sum(result["shap_values"].values()) == pytest.approx(expected, abs=1e-12)
    assert result["probability"] == pytest.approx(expected)
    assert set(result["shap_values"]) == set(X.columns)


def test_shap_known_additive_model():
    class Additive:
        classes_ = np.array([0, 1])
        def predict_proba(self, X):
            p = 0.1 + 0.2 * X.a.to_numpy() + 0.3 * X.b.to_numpy()
            return np.c_[1 - p, p]
    schema = {"numeric": ["a", "b"], "categorical": []}
    bundle = {"pipeline": Additive(), "schema": schema, "background": pd.DataFrame({"a": [0., 0.], "b": [0., 0.]})}
    row = exact_shap(pd.DataFrame({"a": [1.], "b": [1.]}), bundle)[0]
    assert row["base_probability"] == pytest.approx(0.1)
    assert row["shap_values"] == pytest.approx({"a": 0.2, "b": 0.3})


def test_drift_report_detects_injected_changes():
    X, _ = load_dataset()
    reference = build_reference(X, SCHEMAS["loan"])
    assert drift_report(X, reference, SCHEMAS["loan"])["alerts"] == []
    changed = X.assign(income=X.income + 1e6, employment="unseen", credit_score=np.nan)
    assert len(drift_report(changed, reference, SCHEMAS["loan"])["alerts"]) >= 3
