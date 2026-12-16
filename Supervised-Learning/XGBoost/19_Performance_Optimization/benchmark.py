"""Run sequentially. Timings include host input conversion and device transfer."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import tracemalloc
import numpy as np
import xgboost as xgb
from sklearn.datasets import make_friedman1


def measure(method, device, X, y):
    m = xgb.XGBRegressor(tree_method=method, device=device, n_jobs=2, n_estimators=40,
                         max_depth=4, learning_rate=.1, random_state=42)
    tracemalloc.start()
    try:
        start = perf_counter()
        m.fit(X[:16000], y[:16000])
        elapsed = perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    actual = json.loads(m.get_booster().save_config())["learner"]["generic_param"]["device"]
    if not actual.startswith(device):
        return {"skipped": f"Device resolved to {actual}"}
    matrix = xgb.DMatrix(X[16000:], nthread=2)
    start = perf_counter()
    pred = m.get_booster().predict(matrix)
    return dict(device=actual, fit_seconds=elapsed, predict_ms=1000*(perf_counter()-start),
                traced_MiB=peak/2**20, rmse=float(np.mean((pred-y[16000:])**2)**.5),
                model_bytes=len(m.get_booster().save_raw()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    X, y = make_friedman1(20000, n_features=12, noise=1, random_state=42)
    results = {method: measure(method, "cpu", X, y) for method in ["exact", "approx", "hist"]}
    if args.cuda:
        try:
            results["cuda_hist"] = measure("hist", "cuda", X, y)
        except xgb.core.XGBoostError as error:
            results["cuda_hist"] = {"skipped": str(error).splitlines()[0]}
    out = Path(__file__).resolve().parents[1] / "outputs"
    out.mkdir(exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    print(results)
