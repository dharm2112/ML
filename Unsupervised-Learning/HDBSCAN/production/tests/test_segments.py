import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
import api
from segments import customers, pipeline, predict, summary


@pytest.fixture
def service(tmp_path, monkeypatch):
    path = tmp_path / "test.joblib"
    monkeypatch.setattr(api, "MODEL", path)
    api.load.cache_clear()
    with TestClient(api.app) as client:
        yield client, path
    api.load.cache_clear()


def test_round_trip(service):
    client, path = service
    x = customers()
    pipe = pipeline().fit(x)
    joblib.dump(pipe, path)
    assert client.get("/health").status_code == 200
    labels, strengths = predict(pipe, x.head())
    assert np.all((0 <= strengths) & (strengths <= 1))
    result = client.post("/cluster", json=x.iloc[0].to_dict()).json()
    assert result["segment"] == labels[0]
    assert result["strength"] == pytest.approx(strengths[0])


def test_invalid(service):
    client, _ = service
    assert client.get("/health").status_code == 503
    assert client.post("/cluster", json={"days_since": -1, "total": 5, "orders": 2}).status_code == 422


def test_all_noise():
    assert summary(np.array([-1, -1]))["clusters"] == 0
