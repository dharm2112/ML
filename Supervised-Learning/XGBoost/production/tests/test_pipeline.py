import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from api.main import create_app
from src.train import train
from src.predict import load, score
from src.data_loader import read
from src.preprocessing import prepare
from projects import ranking_data
import apis

ROW = dict(tenure_months=12, monthly_charge=79., support_calls=2, contract="monthly")


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    base = tmp_path_factory.mktemp("train")
    train(base / "model", base / "records")
    assert len(list((base / "records").glob("*.json"))) == 1
    return base / "model"


@pytest.fixture(scope="module")
def client(folder):
    with TestClient(create_app(folder)) as http:
        yield http


def test_batch_and_api(folder, client):
    X, y = read("churn", "test")
    a = score(X, load(folder, "json"))
    b = score(X, load(folder, "ubj"))
    np.testing.assert_allclose(a["probabilities"], b["probabilities"])
    assert np.flatnonzero(y.to_numpy() != a["labels"]).tolist() == load(folder)[1]["results"]["tuned"]["errors"]
    assert client.get("/health").json()["version"] == a["version"]
    rows = [ROW, dict(ROW, contract=None, support_calls=None)]
    reply = client.post("/predict", json={"rows": rows})
    assert reply.status_code == 200
    np.testing.assert_allclose(reply.json()["probabilities"],
                               score(pd.DataFrame(rows), load(folder))["probabilities"])
    assert prepare(pd.DataFrame([ROW])).calls_per_month[0] == pytest.approx(2/13)


@pytest.mark.parametrize("rows", [[], [None], [{}], [dict.fromkeys(ROW)], [ROW]*501,
                                  [dict(ROW, contract="unknown")], [dict(ROW, extra=0)],
                                  [dict(ROW, tenure_months=True)], [dict(ROW, monthly_charge=-1)],
                                  [dict(ROW, support_calls=1.2)]])
def test_invalid(client, rows):
    assert client.post("/predict", json={"rows": rows}).status_code == 422


def test_integrity(tmp_path, folder):
    (tmp_path / "manifest.json").write_bytes((folder / "manifest.json").read_bytes())
    (tmp_path / "model.ubj").write_bytes(b"broken")
    with pytest.raises(ValueError, match="integrity"):
        load(tmp_path)


def test_groups():
    X, y, qid = ranking_data()
    assert np.all(np.diff(qid) >= 0)
    assert len(X) == len(y) == len(qid)
    assert np.all(y.reshape(-1, 8).sum(axis=1) == 2)


def test_native_wrapper(tmp_path):
    assert 1 <= apis.compare(tmp_path) <= 180
