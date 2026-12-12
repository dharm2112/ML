"""Load once for repeated batches; reject unknown artifact schema versions."""
from time import perf_counter
import joblib
from .config import MODEL_PATH, SCHEMA_VERSION
from .data_loader import validate_input, load_dataset


def load_model(path=MODEL_PATH):
    bundle = joblib.load(path)  # Trusted local artifacts only.
    if bundle.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported model schema version")
    return bundle


def predict(frame, bundle):
    X = validate_input(frame, bundle["schema"])
    return bundle["pipeline"].predict(X)


if __name__ == "__main__":
    bundle = load_model()
    X, _ = load_dataset(split="test")
    predict(X.head(), bundle)  # Warm up; timed batch includes validation/preprocessing.
    start = perf_counter()
    labels = predict(X, bundle)
    print("First labels:", labels[:5], "100-row batch milliseconds:", (perf_counter() - start) * 1000)
