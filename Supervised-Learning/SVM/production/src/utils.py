import json
import logging
import joblib
from .config import MODEL, VERSION, ROOT


def logger():
    folder = ROOT / "production" / "logs"
    folder.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, handlers=[
        logging.FileHandler(folder / "workflow.log"), logging.StreamHandler()])
    return logging.getLogger("svm")


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_model(path=MODEL):
    # Loading Joblib can execute code. Use only trusted training artifacts.
    try:
        bundle = joblib.load(path)
    except FileNotFoundError as exc:
        raise FileNotFoundError("Run python -m src.train before inference") from exc
    if bundle.get("version") != VERSION:
        raise ValueError("Unsupported model version")
    return bundle
