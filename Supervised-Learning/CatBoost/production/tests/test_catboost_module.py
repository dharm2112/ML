import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import create_app
from churn import DATA, Predictor, features, train
from ordered import TinyBoost, encode, route
from projects import fraud, housing, multiclass, ranking

ROW = dict(tenure_months=8, monthly_charge=77, support_calls=4, contract="monthly")


def test_encoding():
    ctr, mapping = encode("ABAA", [1, 0, 0, 1])
    np.testing.assert_allclose(ctr, [.5, .5, .75, .5])
    assert mapping == {"A": .625, "B": .25}


def test_future_labels():
    original = encode("ABAA", [1, 0, 0, 1])[0]
    changed = encode("ABAA", [1, 0, 1, 0])[0]
    np.testing.assert_array_equal(original[:3], changed[:3])
    assert original[-1] != changed[-1]


def test_symmetric():
    x = np.array([[0,0], [0,1], [1,0], [1,1]])
    np.testing.assert_array_equal(route(x, [(0,.5), (1,.5)]), [0,1,2,3])


def test_unseen():
    model = TinyBoost().fit([21,22,20,23], "ABAA", [1,0,0,1])
    assert np.isfinite(model.predict([20], ["unseen"])).all()
    assert all(len(v) == 2**len(r) for r,v in model.trees)


def test_regression():
    result = housing()
    assert result["rmse"] >= result["mae"] >= 0


def test_fraud():
    result = fraud()
    assert sum(map(sum, result["tuned"]["confusion"])) == 100
    assert result["tuned"]["auc"] == result["default"]["auc"]


def test_other_tasks():
    assert sum(multiclass()["first"]) == pytest.approx(1)
    assert 0 <= ranking() <= 1


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    folder = tmp_path_factory.mktemp("cat")
    report = train(folder)
    predictor = Predictor(folder)
    test = features(pd.read_csv(DATA / "churn_test.csv"))
    raw = predictor.model.predict(test, prediction_type="RawFormulaVal")
    assert raw[0] == pytest.approx(report["first_logit"])
    assert sum(report["first_shap"].values()) == pytest.approx(raw[0])
    assert predictor.model.tree_count_ == report["rounds"]
    with TestClient(create_app(folder)) as client:
        yield client, predictor


def test_api(fitted):
    client, predictor = fitted
    assert client.get("/health").json()["model"] == "cat-churn-v1"
    rows = [ROW, dict(ROW, contract=None, support_calls=None)]
    p = client.post("/predict", json=rows).json()["probabilities"]
    assert p == pytest.approx(predictor.predict(rows))
    assert all(0 <= v <= 1 for v in p)


@pytest.mark.parametrize("bad", [[], [ROW]*257, [{}], [dict(ROW, contract="other")],
                                 [dict(ROW, extra=1)], [dict(ROW, support_calls=-1)],
                                 [dict(ROW, monthly_charge="77")], [dict(ROW, support_calls=1.1)]])
def test_reject(fitted, bad):
    assert fitted[0].post("/predict", json=bad).status_code == 422
