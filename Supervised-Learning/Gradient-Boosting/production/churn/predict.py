from time import perf_counter
import joblib
import sklearn
from .config import MODEL, VERSION
from .data import validate


def load(path=MODEL):
    if not path.is_file():
        raise FileNotFoundError("Run python -m churn.train first")
    # Only deserialize trusted local artifacts.
    bundle = joblib.load(path)
    if bundle["version"] != VERSION or bundle["sklearn"] != sklearn.__version__:
        raise ValueError("Incompatible bundle. Retrain in this environment.")
    return bundle


def predict(rows, bundle):
    start = perf_counter()
    X = validate(rows)
    p = bundle["model"].predict_proba(X)[:, 1]
    elapsed = (perf_counter() - start) * 1000
    return dict(version=bundle["version"], probabilities=p.tolist(),
                churn=(p >= .5).astype(int).tolist(), batch_ms=elapsed,
                mean_probability_delta=float(p.mean() - bundle["prior"]),
                missing_rate_delta=float(X.isna().to_numpy().mean() - bundle["missing_rate"]),
                monthly_share_delta=float((X.contract == "monthly").mean() - bundle["monthly_share"]))


if __name__ == "__main__":
    print(predict([dict(tenure_months=8, monthly_charge=75, support_calls=4,
                        contract="monthly")], load()))
