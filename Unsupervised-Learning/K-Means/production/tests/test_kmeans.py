import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from api import create_app
from lloyd import Lloyd, update, sample, squared
from predict import Service
from projects import rfm, transactions
from segments import mall
from train import train


def test_reference():
    x = sample()
    m = Lloyd().fit(x)
    with threadpool_limits(limits=1):
        other = KMeans(3, init=m.history_[0], n_init=1, tol=0).fit(x)
    assert adjusted_rand_score(m.labels_, other.labels_) == 1
    assert m.inertia_ == pytest.approx(other.inertia_)
    assert m.inertia_ == min(m.costs_)
    costs = [squared(x, c).min(1).sum() for c in m.history_]
    assert np.all(np.diff(costs) <= 1e-9)


def test_manual():
    x = [[1], [3], [9], [11]]
    m = Lloyd(2, init="random", max_iter=1)
    labels = m.fit_predict(x)
    np.testing.assert_array_equal(labels, m.predict(x))
    assert m.n_iter_ == 1
    np.testing.assert_allclose(Lloyd(1).fit(x).cluster_centers_, [[6]])


def test_empty_cluster():
    x = np.array([[0.], [1.], [9.]])
    centers = update(x, np.zeros(3, dtype=int), np.array([0.,1.,81.]), 2)
    np.testing.assert_allclose(centers, [[.5],[9.]])


@pytest.mark.parametrize("bad", [[], [[1],[1]], [[np.inf],[2]], [[1],[np.nan]], [1,2]])
def test_invalid(bad):
    with pytest.raises(ValueError):
        Lloyd(2).fit(bad)


def test_rfm():
    df = transactions()
    features = rfm(df)
    assert features.frequency.sum() == len(df)
    assert features.monetary.sum() == pytest.approx(df.amount.sum())
    assert features.recency.min() > 0


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    path = tmp_path_factory.mktemp("km")/"model.joblib"
    report = train(path)
    assert sum(p["count"] for p in report["profiles"]) == 200
    with TestClient(create_app(path)) as client:
        yield Service(path), client


def test_reload(service):
    loaded, client = service
    x = mall()
    rows = x.to_dict("records")
    result = client.post("/predict", json=rows).json()
    assert client.get("/health").json()["version"] == "mall-v1"
    np.testing.assert_array_equal(result["clusters"], loaded.bundle["pipe"]["cluster"].labels_)
    assert not result["monitoring"]["alert"]
    assert loaded.score([rows[0]]*100)["monitoring"]["alert"]


@pytest.mark.parametrize("bad", [[], [{}], [{"income_k":-1,"spending_score":50}],
                                 [{"income_k":50,"spending_score":101}],
                                 [{"income_k":50,"spending_score":1,"id":3}],
                                 [{"income_k":"50","spending_score":1}]])
def test_api_invalid(service, bad):
    assert service[1].post("/predict", json=bad).status_code == 422
