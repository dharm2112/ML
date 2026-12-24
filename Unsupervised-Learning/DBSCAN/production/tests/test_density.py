import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

from api import create_app
from density import Density, sample, shared
from predict import Service, assign
from segments import mall
from train import train


def test_trace_relabels_noise():
    m = Density(trace=True).fit(sample())
    assert m.history_[0][1][0] == -1
    assert m.labels_.tolist() == [0,0,0,0,1,1,1,-1]
    assert m.core_sample_indices_.tolist() == [1,2,5]
    assert np.flatnonzero(m.border_).tolist() == [0,3,4,6]
    assert m.visited_.all()


def test_border_does_not_bridge():
    x = shared()
    a = Density(1,4).fit(x)
    b = Density(1,4).fit(x[::-1])
    assert a.border_[4] and b.border_[4]
    assert a.labels_[0] != a.labels_[-1]
    assert a.labels_[0] == a.labels_[4]
    assert b.labels_[::-1][0] != b.labels_[4]


@pytest.mark.parametrize("p", [1, 2, 3])
def test_reference(p):
    x, _ = make_moons(160, noise=.06, random_state=42)
    a = Density(.22, 5, p=p).fit(x)
    b = DBSCAN(eps=.22, min_samples=5, metric="minkowski", p=p).fit(x)
    assert adjusted_rand_score(a.labels_, b.labels_) == 1
    np.testing.assert_array_equal(a.core_sample_indices_, b.core_sample_indices_)
    np.testing.assert_array_equal(a.components_, b.components_)


def test_special_cases():
    assert Density(1, 1).fit_predict([[0],[3]]).tolist() == [0,1]
    assert Density(1, 3).fit_predict([[0],[1]]).tolist() == [-1,-1]
    assert Density(1, 2).fit_predict([[0],[0],[1]]).tolist() == [0,0,0]


@pytest.mark.parametrize("bad", [[], [1], [[np.inf]], [[np.nan]]])
def test_invalid(bad):
    with pytest.raises(ValueError):
        Density().fit(bad)


def test_core_rule():
    bundle = dict(cores=np.array([[-1.],[1.]]), core_labels=np.array([0,1]), eps=1.)
    labels, _, ambiguous = assign(np.array([[0.],[4.]]), bundle)
    assert labels.tolist() == [0,-1] and ambiguous == [True,False]
    assert assign([[1.]], dict(cores=[]))[0][0] == -1


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    path = tmp_path_factory.mktemp("density")/"model.joblib"
    report = train(path)
    with TestClient(create_app(path)) as client:
        yield Service(path), client, report


def test_serving(fitted):
    service, client, report = fitted
    rows = mall().to_dict("records")
    replay = client.post("/predict", json=rows).json()
    assert client.get("/health").json()["version"] == "dbscan-v1"
    assert replay["clusters"] == service.score(rows)["clusters"]
    assert np.mean(np.equal(report["labels"], replay["clusters"])) == report["replay_agreement"]
    assert not replay["monitoring"]["alert"]
    # Incoming rows cannot make one another core under this frozen rule.
    shifted = service.score([{"income_k":200,"spending_score":98}]*100)
    assert shifted["monitoring"]["alert"] and set(shifted["clusters"]) == {-1}


@pytest.mark.parametrize("bad", [[], [{}], [{"income_k":-1,"spending_score":45}],
                                 [{"income_k":75,"spending_score":101}],
                                 [{"income_k":40,"spending_score":70,"extra":5}],
                                 [{"income_k":"50","spending_score":20}]])
def test_api_invalid(fitted, bad):
    assert fitted[1].post("/predict", json=bad).status_code == 422
