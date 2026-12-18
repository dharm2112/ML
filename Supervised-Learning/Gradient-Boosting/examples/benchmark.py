"""Compare fit time and peak traced allocations, excluding input generation."""
from pathlib import Path
from time import perf_counter
import json
import tracemalloc
import numpy as np
from sklearn.datasets import make_classification, make_friedman1
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor)
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits


def benchmark():
    report = {}
    for problem in ["classification", "regression"]:
        if problem == "classification":
            X, y = make_classification(12000, n_features=10, n_informative=7, random_state=42)
            pair = GradientBoostingClassifier, HistGradientBoostingClassifier
        else:
            X, y = make_friedman1(12000, noise=1., random_state=42)
            pair = GradientBoostingRegressor, HistGradientBoostingRegressor
        train, test, labels, truth = train_test_split(X, y, test_size=.15, random_state=42)
        for model in [pair[0](n_estimators=30, max_depth=3, min_samples_leaf=20, random_state=42),
                      pair[1](max_iter=30, max_depth=3, early_stopping=False, random_state=42)]:
            tracemalloc.start()
            start = perf_counter()
            model.fit(train, labels)
            elapsed = perf_counter() - start
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            metric = "accuracy" if problem == "classification" else "r2"
            report[type(model).__name__] = {metric: model.score(test, truth),
                                            "seconds": elapsed, "traced_MiB": peak / 2**20}
    return report


def constraints():
    rng = np.random.default_rng(42)
    X = np.column_stack([rng.normal(size=600), rng.integers(0, 3, 600), rng.normal(size=600)])
    y = X[:, 0] + (X[:, 1] == 1) + .1 * X[:, 2]
    X[::10, 0] = np.nan
    # Keep categorical columns first to match the internal histogram layout.
    X = X[:, [1, 0, 2]]
    m = HistGradientBoostingRegressor(categorical_features=[0], monotonic_cst=[0, 1, 0],
                                      interaction_cst=[{0, 1}, {2}], early_stopping=True,
                                      max_bins=64, random_state=42).fit(X, y)
    grid = np.zeros((100, 3))
    grid[:, 1] = np.linspace(-3, 3, 100)
    assert np.all(np.diff(m.predict(grid)) >= -1e-10)
    print("Iterations and missing-value example", m.n_iter_, m.predict([[1, np.nan, 0]]))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        constraints()
        results = benchmark()
    print(results)
    out = Path(__file__).resolve().parents[1] / "outputs"
    out.mkdir(exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
