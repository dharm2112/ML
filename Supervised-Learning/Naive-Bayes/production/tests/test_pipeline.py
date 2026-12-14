from http.client import HTTPConnection
import json
from threading import Thread

import pytest
from sklearn.feature_extraction.text import CountVectorizer

from src.api import server
from src.data_loader import split, validate
from src.evaluate import monitor
from src.predict import predict
from src.train import train
from src.utils import load


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "test.joblib"
    original = train(path)
    saved = load(path)
    assert predict(["free"], original) == predict(["free"], saved)
    assert json.loads(path.with_suffix(".json").read_text())["version"] == saved["version"]
    return saved


@pytest.mark.parametrize("bad", [[], None, "message", ["  "], [1], ["x" * 10001], ["hi"] * 1001])
def test_input(bad):
    with pytest.raises(ValueError):
        validate(bad)


def test_train_only(bundle):
    train_x, test_x, _, _ = split()
    vocab = bundle["pipeline"]["words"].vocabulary_
    assert vocab == CountVectorizer().fit(train_x).vocabulary_
    assert set(CountVectorizer().fit(test_x).vocabulary_) - set(vocab)



def test_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load(tmp_path / "missing.joblib")


def test_unknown(bundle):
    row, = predict(["zzunknown"], bundle)
    assert row["no_known_terms"]
    assert row["spam_probability"] == pytest.approx(bundle["training_spam_rate"])
    report = monitor(["zzunknown"], bundle, ["ham"])
    assert report["auc"] is None and report["no_known_terms_rate"] == 1


def test_http(bundle):
    with server(bundle, port=0) as service:
        thread = Thread(target=service.serve_forever, daemon=True)
        thread.start()
        try:
            for payload, status in [({"texts": ["free"]}, 200), ({"texts": []}, 400),
                                    ({"texts": ["x" * 65536]}, 413)]:
                client = HTTPConnection(*service.server_address, timeout=5)
                client.request("POST", "/predict", json.dumps(payload))
                response = client.getresponse()
                body = json.loads(response.read())
                client.close()
                assert response.status == status
                if status == 200:
                    assert body["predictions"] == predict(payload["texts"], bundle)
        finally:
            service.shutdown()
            thread.join()
