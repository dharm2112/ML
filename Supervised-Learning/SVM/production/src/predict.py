from time import perf_counter
from .data_loader import load_split, validate
from .utils import load_model, logger


def predict(frame, bundle):
    X = validate(frame, bundle["columns"])
    probability = bundle["model"].predict_proba(X)[:, 1]
    return (probability > 0.5).astype(int), probability


if __name__ == "__main__":
    log = logger()
    bundle = load_model()
    _, X, _, _ = load_split()
    predict(X.head(), bundle)
    start = perf_counter()
    labels, scores = predict(X, bundle)
    log.info("%d rows in %.2f ms, first labels %s", len(X), (perf_counter() - start) * 1000, labels[:5])
