from io import BytesIO
import json
from types import SimpleNamespace
import numpy as np
import pytest

from churn.api import Handler
from churn.data import validate, read
from churn.predict import predict, load
from churn.train import train
from projects import fraud

ROW = dict(tenure_months=8, monthly_charge=75, support_calls=4, contract="monthly")


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    path = tmp_path_factory.mktemp("bundle") / "churn.joblib"
    meta = train(path)
    assert path.with_suffix(".json").is_file()
    result = load(path)
    assert result["params"] == meta["params"]
    return result


@pytest.mark.parametrize("rows", [[], [None], [{}], [dict(ROW, contract="trial")],
                                  [dict(ROW, monthly_charge=-1)], [dict(ROW, support_calls=2.5)],
                                  [dict(ROW, tenure_months=True)], [dict(ROW, monthly_charge=np.inf)],
                                  [dict.fromkeys(ROW)], [ROW]*501])
def test_reject_invalid(rows):
    with pytest.raises(ValueError):
        validate(rows)


def test_reload(bundle):
    a, _ = read("churn", "train")
    b, y = read("churn", "test")
    medians = bundle["model"]["prepare"].named_transformers_["numeric"].statistics_
    np.testing.assert_allclose(medians[:3], a.iloc[:, :3].median())
    pred = predict(json.loads(b.to_json(orient="records")), bundle)
    assert np.flatnonzero(y.to_numpy() != pred["churn"]).tolist() == bundle["tuned"]["error_positions"]
    assert len(predict([dict(ROW, contract=None, tenure_months=None)], bundle)["churn"]) == 1


def test_threshold():
    result = fraud()
    assert sum(result["selected"]["matrix"][1]) == 3
    assert 0 <= result["selected"]["threshold"] <= 1


class MemoryRequest:
    def __init__(self, request):
        self.input = BytesIO(request)
        self.output = BytesIO()

    def makefile(self, *args):
        return self.input

    def sendall(self, data):
        self.output.write(data)


@pytest.mark.parametrize("path,data,status", [
    ("/predict", json.dumps([ROW]).encode(), 200), ("/predict", b"[]", 400),
    ("/predict", b"{", 400), ("/predict", b"x"*131073, 413), ("/other", b"[]", 404)],
    ids=["valid", "empty", "malformed", "oversized", "unknown"])
def test_http(bundle, path, data, status):
    header = f"POST {path} HTTP/1.0\r\nContent-Length: {len(data)}\r\n\r\n"
    request = MemoryRequest(header.encode() + data)
    Handler(request, ("127.0.0.1", 0), SimpleNamespace(bundle=bundle))
    headers, body = request.output.getvalue().split(b"\r\n\r\n", 1)
    assert int(headers.split()[1]) == status
    if status == 200:
        assert json.loads(body)["probabilities"] == predict([ROW], bundle)["probabilities"]
