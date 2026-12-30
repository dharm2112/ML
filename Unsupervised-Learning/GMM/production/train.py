import time
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from segments import MODEL, pipeline, inspect_batch, customers, save, infer


def train():
    fit, holdout = train_test_split(customers(), test_size=.2, random_state=42)
    pipe = pipeline().fit(fit)
    baseline = inspect_batch(pipe, fit)
    if not baseline["converged"]:
        raise RuntimeError("Review model convergence before saving")
    save("baseline.json", dict(training=baseline, holdout=inspect_batch(pipe, holdout)))
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL)
    restored = joblib.load(MODEL)
    row = holdout.iloc[:1]
    np.testing.assert_allclose(infer(restored, row)[0], infer(pipe, row)[0])
    times = []
    for _ in range(100):
        start = time.perf_counter()
        infer(restored, row)
        times.append((time.perf_counter() - start)*1000)
    print("Single-row latency in ms, p50 and p95", np.percentile(times, [50, 95]))
    return restored


if __name__ == "__main__":
    train()
