import json
import logging
import joblib
from .config import MODEL, VERSION


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load(path=MODEL):
    # Load only trusted artifacts. Joblib deserialization can execute code.
    if not path.is_file():
        raise FileNotFoundError("Run python -m src.train first")
    bundle = joblib.load(path)
    if bundle.get("version") != VERSION:
        raise ValueError("Incompatible model version")
    return bundle


def logger():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    return logging.getLogger("naive_bayes")
