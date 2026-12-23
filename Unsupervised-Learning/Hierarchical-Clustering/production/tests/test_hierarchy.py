import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.cluster.hierarchy import linkage as reference
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from api import create_app
from hierarchy import cut, distances, linkage, sample
from predict import Service
from segments import mall
from train import train


@pytest.mark.parametrize("method", ["single", "complete", "average", "centroid", "ward"])
def test_tree(method):
    x = np.random.default_rng(42).normal(size=(15, 4))
    z = linkage(x, method)
    np.testing.assert_allclose(z, reference(x, method=method), atol=1e-10)
    assert z[-1,3] == len(x)
    for k in range(1, len(x)+1):
        assert len(set(cut(z, k=k))) == k
    if method != "centroid":
        sk = AgglomerativeClustering(3, linkage=method).fit_predict(x)
        assert adjusted_rand_score(sk, cut(z, k=3)) == 1


def test_example():
    z = linkage(sample())
    np.testing.assert_allclose(z, [[0,1,2,2],[2,3,3,2],[4,5,7.5,4]])
    np.testing.assert_array_equal(cut(z, height=3), [0,0,1,1])
    assert distances([[0,0],[3,4]], "manhattan")[0,1] == 7


def test_duplicates():
    assert linkage([[1],[1],[2]])[0,2] == 0


def test_inversion():
    z = linkage([[0,0],[2,0],[1,1.8]], "centroid")
    assert z[1,2] < z[0,2]
    with pytest.raises(ValueError):
        cut(z, height=1.9)


def test_invalid():
    with pytest.raises(ValueError):
        linkage(sample(), "ward", "manhattan")
    with pytest.raises(ValueError):
        distances([[1], [np.nan]])
    with pytest.raises(ValueError):
        cut(linkage(sample()), k=5)


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    path = tmp_path_factory.mktemp("tree")/"demo.joblib"
    report = train(path)
    assert sum(row["count"] for row in report["profiles"]) == len(mall())
    with TestClient(create_app(path)) as client:
        yield Service(path), client, report


def test_reload(fitted):
    service, client, report = fitted
    rows = mall().to_dict("records")
    assert client.get("/health").json()["version"] == "ward-v1"
    result = client.post("/predict", json=rows).json()
    assert result["clusters"] == service.score(rows)["clusters"]
    assert np.mean(service.bundle["tree"].labels_ == result["clusters"]) == report["prototype_agreement"]
    assert not result["monitoring"]["alert"]
    assert service.score([rows[0]]*100)["monitoring"]["alert"]


@pytest.mark.parametrize("bad", [[], [{}], [{"income_k":-1,"spending_score":45}],
                                 [{"income_k":75,"spending_score":101}],
                                 [{"income_k":40,"spending_score":70,"extra":5}],
                                 [{"income_k":"50","spending_score":20}]])
def test_api_validation(fitted, bad):
    assert fitted[1].post("/predict", json=bad).status_code == 422
