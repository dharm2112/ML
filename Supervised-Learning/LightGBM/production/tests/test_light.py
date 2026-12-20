import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import create_app
from churn import DATA, Predictor, features, train
from histogram import HistogramBoost, histogram, soft
from internals import bundle, sample
from projects import queries, ranking

X = np.arange(1, 5)[:, None]
Y = [2, 4, 8, 10]
ROW = dict(tenure_months=8, monthly_charge=77, support_calls=4, contract="monthly")


def test_bins():
    sums = histogram(np.array([0, 0, 1, 1]), [4, 2, -2, -4], np.ones(4), 2)
    np.testing.assert_array_equal(sums, [[6, 2, 2], [-6, 2, 2]])
    assert soft(-6, 1) == -5


def test_gain():
    model = HistogramBoost(rounds=1, rate=.5, bins=4).fit(X, Y)
    assert model.trace == [(1, 0, 1, 12.)]
    np.testing.assert_allclose(model.predict(X), [5, 5, 7, 7])


def test_best_first():
    model = HistogramBoost(rounds=1, leaves=3, l2=0).fit(X, [0, 0, 8, 12])
    assert [s[0] for s in model.trace] == [1, 3]


@pytest.mark.parametrize("settings", [dict(minimum=3), dict(gamma=12), dict(l1=6)])
def test_stop(settings):
    assert not HistogramBoost(**settings).fit(X, Y).trace


def test_sequence():
    model = HistogramBoost().fit(X, Y)
    assert np.mean((model.predict(X) - Y)**2) < 10
    with pytest.raises(ValueError):
        model.predict([[np.nan]])


def test_sampling():
    rows, weights = sample(np.arange(10), 2, 2)
    assert set(rows[:2]) == {8, 9}
    assert weights.sum() == 10
    np.testing.assert_array_equal(bundle(np.eye(2)), [1, 2])
    with pytest.raises(ValueError):
        bundle(np.ones((1, 2)))


def test_groups():
    x, y, groups = queries(10, 42)
    assert sum(groups) == len(x) == len(y)
    assert 0 <= ranking()["ndcg3"] <= 1


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    folder = tmp_path_factory.mktemp("native")
    report = train(folder)
    predictor = Predictor(folder)
    test = pd.read_csv(DATA / "churn_test.csv")
    raw = predictor.model.predict(features(test), raw_score=True, num_threads=1)
    assert raw[0] == pytest.approx(report["first_logit"])
    assert sum(report["first_shap"].values()) == pytest.approx(raw[0])
    with TestClient(create_app(folder)) as client:
        yield client, predictor


def test_service(fitted):
    client, predictor = fitted
    assert client.get("/health").json()["rounds"] > 0
    rows = [ROW, dict(ROW, contract=None, support_calls=None)]
    pred = client.post("/predict", json=rows).json()["probabilities"]
    assert pred == pytest.approx(predictor.predict(rows))
    assert all(0 <= p <= 1 for p in pred)


@pytest.mark.parametrize("bad", [[], [ROW]*257, [{}], [dict(ROW, contract="other")],
                                 [dict(ROW, extra=1)], [dict(ROW, support_calls=-2)],
                                 [dict(ROW, monthly_charge="77")]])
def test_rejections(fitted, bad):
    assert fitted[0].post("/predict", json=bad).status_code == 422
