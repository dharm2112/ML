import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.cluster import OPTICS, cluster_optics_dbscan
from sklearn.metrics import adjusted_rand_score

from api import create_app
from ordering import Ordering, sample
from predict import Service
from train import train

ROW = dict(income_k=80, spending_score=85)


def test_manual():
    model = Ordering().fit(sample())
    assert model.ordering_.tolist() == [0,2,3,1,4,5,6]
    assert model.processed_.all()
    np.testing.assert_allclose(model.reachability_[model.ordering_],
                               [np.inf,3,2,np.inf,5,3,np.inf])
    assert model.predecessor_.tolist() == [-1,-1,0,2,1,4,-1]
    assert model.extract(5).tolist() == [0,1,0,0,1,1,-1]
    assert model.extract(3).tolist() == [0,-1,0,0,1,1,-1]


@pytest.mark.parametrize("p", [1,2,3])
def test_sklearn(p):
    x = np.random.default_rng(42).normal(size=(50,3))
    manual = Ordering(5,2,p).fit(x)
    sk = OPTICS(min_samples=5, max_eps=2, metric="minkowski", p=p).fit(x)
    np.testing.assert_array_equal(manual.ordering_, sk.ordering_)
    np.testing.assert_allclose(manual.core_distances_, sk.core_distances_)
    np.testing.assert_allclose(manual.reachability_, sk.reachability_)
    for eps in [.5,1.,2.]:
        labels = cluster_optics_dbscan(ordering=sk.ordering_, reachability=sk.reachability_,
                                       core_distances=sk.core_distances_, eps=eps)
        np.testing.assert_array_equal(manual.extract(eps), labels)


def test_duplicates():
    m = Ordering(2,1).fit([[0],[0],[1],[10]])
    assert m.core_distances_[0] == 0
    assert m.extract(1).tolist() == [0,0,0,-1]


def test_no_cores():
    m = Ordering(2,.1).fit(sample())
    assert np.all(m.extract(.1)==-1)
    assert np.all(np.isinf(m.reachability_))


@pytest.mark.parametrize("bad", [[], [[0],[1]], [1,2,3], [[1],[2],[np.inf]]])
def test_validation(bad):
    with pytest.raises(ValueError):
        Ordering().fit(bad)


def test_cap():
    with pytest.raises(ValueError):
        Ordering().fit(sample()).extract(6)


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    path = tmp_path_factory.mktemp("optics")/"test.joblib"
    report = train(path)
    service = Service(path)
    assert report["labels"] == service.bundle["model"].labels_.tolist()
    assert len(report["ordering"]) == 200
    with TestClient(create_app(path)) as client:
        yield service, client


def test_batch(fitted):
    service, client = fitted
    baseline = service.bundle["model"].labels_.copy()
    assert client.get("/health").json()["version"] == "optics-v1"
    result = client.post("/cluster",json=[ROW]).json()
    assert result == service.score([ROW])
    assert len(result["clusters"]) == 1
    assert -1 <= result["reference_ari"] <= 1
    service.score([dict(income_k=300, spending_score=1)]*20)
    np.testing.assert_array_equal(service.bundle["model"].labels_, baseline)


@pytest.mark.parametrize("bad", [[], [{}], [ROW]*101, [dict(ROW, extra=0)],
                                 [dict(ROW, income_k=-1)], [dict(ROW, spending_score=101)]])
def test_invalid_request(fitted, bad):
    assert fitted[1].post("/cluster", json=bad).status_code == 422
