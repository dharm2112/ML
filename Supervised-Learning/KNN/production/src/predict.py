"""Load a trusted local artifact and validate named features before predicting."""
from time import perf_counter

import joblib

from .config import MODEL_PATH
from .data_loader import load_split, validate_input


def predict(frame, path=MODEL_PATH):
    bundle = joblib.load(path)  # Only load artifacts you trust: joblib can execute code.
    frame = validate_input(frame, bundle["feature_columns"])
    start = perf_counter()
    predictions = bundle["pipeline"].predict(frame)
    elapsed_ms = (perf_counter() - start) * 1000
    return predictions, elapsed_ms


if __name__ == "__main__":
    _, X_test, _, _ = load_split()
    labels, elapsed = predict(X_test.head())
    print("Predictions:", labels, "Batch prediction milliseconds:", round(elapsed, 3))
