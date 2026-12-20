"""Single-thread CPU baselines. Peak allocations only include Python tracing."""
import sys
import tracemalloc
from pathlib import Path
from time import perf_counter

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from churn import OUT, save


def run():
    x, y = make_classification(n_samples=6000, n_features=24, n_informative=10, random_state=42)
    a, b, labels, actual = train_test_split(x, y, random_state=42, stratify=y)
    params = dict(n_estimators=60, random_state=42, learning_rate=.1, max_depth=5)
    models = {"LightGBM": LGBMClassifier(**params, verbosity=-1, n_jobs=1),
              "LightGBM-31bins": LGBMClassifier(**params, max_bin=31, verbosity=-1, n_jobs=1),
              "XGBoost": XGBClassifier(**params, n_jobs=1, tree_method="hist"),
              "CatBoost": CatBoostClassifier(**params, thread_count=1, verbose=False,
                                            allow_writing_files=False)}
    results = {}
    for name, model in models.items():
        tracemalloc.start()
        start = perf_counter()
        model.fit(a, labels)
        seconds = perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        p = model.predict_proba(b)[:, 1]
        start = perf_counter()
        for _ in range(10):
            model.predict_proba(b)
        results[name] = dict(fit_s=seconds, batch_ms=(perf_counter() - start) * 100,
                             peak_python_bytes=peak, auc=roc_auc_score(actual, p))
    return results


if __name__ == "__main__":
    results = run()
    save(OUT / "benchmark.json", results)
    print(results)
