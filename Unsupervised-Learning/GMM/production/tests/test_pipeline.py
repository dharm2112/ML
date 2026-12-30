import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
import api
from segments import pipeline, customers, inspect_batch, infer


@pytest.mark.parametrize("kind", ["spherical", "diag", "full", "tied"])
def test_diagnostics(kind):
    x = customers()
    x.iloc[0, 0] = np.nan
    pipe = pipeline().set_params(gaussianmixture__covariance_type=kind).fit(x)
    report = inspect_batch(pipe, x)
    assert report["converged"] and report["min_eigenvalue"] > 0
    assert sum(report["mean_memberships"]) == pytest.approx(1)
    assert sum(report["hard_counts"]) == len(x)


def test_service(tmp_path, monkeypatch):
    path = tmp_path / "test.joblib"
    monkeypatch.setattr(api, "MODEL", path)
    api.load.cache_clear()
    x = customers()
    pipe = pipeline().fit(x)
    with TestClient(api.app) as client:
        assert client.get("/health").status_code == 503
        joblib.dump(pipe, path)
        assert client.get("/health").status_code == 200
        profile = x.iloc[0].to_dict()
        result = client.post("/cluster", json=profile).json()
        p, scores = infer(pipe, x.head(1))
        np.testing.assert_allclose(result["probabilities"], p[0])
        assert result["component"] == p.argmax()
        assert result["log_density"] == pytest.approx(scores[0])
        assert client.post("/cluster", json=dict(profile, total=-1)).status_code == 422
    api.load.cache_clear()
