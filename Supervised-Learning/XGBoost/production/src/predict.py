import argparse
import json
from time import perf_counter
import pandas as pd
import xgboost as xgb
from .config import CONTRACTS, VERSION, MODELS, OUT, DATA
from .preprocessing import prepare
from .evaluate import profile
from .utils import digest, event


def load(folder=MODELS, ext="ubj"):
    if ext not in ("ubj", "json"):
        raise ValueError("Use json or ubj")
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    path = folder / ("model." + ext)
    if (meta["version"] != VERSION or meta["contracts"] != CONTRACTS or
            meta["library"] != xgb.__version__ or digest(path) != meta["files"][path.name]):
        raise ValueError("Model integrity or version mismatch")
    model = xgb.XGBClassifier(n_jobs=2, enable_categorical=True, device="cpu")
    model.load_model(path)
    return model, meta


def score(X, bundle):
    start = perf_counter()
    model, meta = bundle
    features = prepare(X)
    if features.columns.tolist() != meta["features"]:
        raise ValueError("Incompatible feature order")
    p = model.predict_proba(features)[:, 1]
    drift = {k: v - meta["reference"][k] for k, v in profile(X, p).items()}
    elapsed = 1000 * (perf_counter() - start)
    event("score", version=VERSION, rows=len(p), ms=elapsed, drift=drift)
    return dict(version=VERSION, probabilities=p.tolist(), labels=(p >= .5).astype(int).tolist(),
                drift=drift, milliseconds=elapsed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, help="CSV with exactly four feature columns")
    args = parser.parse_args()
    frame = (pd.read_csv(args.input) if args.input else
             pd.read_csv(DATA / "churn_test.csv").drop(columns="churned"))
    result = score(frame, load())
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(dict(probability=result["probabilities"], predicted=result["labels"])).to_csv(
        OUT / "batch.csv", index=False)
    print("Rows", len(frame), "batch ms", result["milliseconds"], "drift", result["drift"])
