"""Single-thread numeric baseline and deployed churn scoring profile."""
import sys
from pathlib import Path
from time import perf_counter

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
import psutil
from sklearn.datasets import make_classification
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from churn import BASE, DATA, MODEL, OUT, Predictor, save


def latency(call):
    call()
    times = []
    for _ in range(20):
        start = perf_counter()
        call()
        times.append((perf_counter()-start)*1000)
    return dict(median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)))


def run(gpu=False):
    process = psutil.Process()
    rows = pd.read_csv(DATA / "churn_test.csv").drop(columns="churned")
    records = rows.astype(object).where(rows.notna(), None).to_dict("records")
    before = process.memory_info().rss
    service = Predictor()
    profile = dict(model_bytes=(MODEL/"trees.cbm").stat().st_size, rss_before=before,
                   batch_100=latency(lambda: service.predict(records)),
                   single=latency(lambda: service.predict(records[:1])),
                   rss_after=process.memory_info().rss)
    x, y = make_classification(n_samples=6000, n_features=24, n_informative=10, random_state=42)
    a, b, labels, truth = train_test_split(x, y, stratify=y, random_state=42)
    shared = dict(n_estimators=60, random_state=42)
    models = {"CatBoost": CatBoostClassifier(**BASE, iterations=60, depth=5, learning_rate=.1),
              "LightGBM": LGBMClassifier(**shared, max_depth=5, verbosity=-1, n_jobs=1),
              "XGBoost": XGBClassifier(**shared, max_depth=5, learning_rate=.1, n_jobs=1),
              "Gradient Boosting": GradientBoostingClassifier(**shared),
              "Random Forest": RandomForestClassifier(**shared, n_jobs=1),
              "AdaBoost": AdaBoostClassifier(**shared)}
    if gpu:
        models["CatBoost GPU"] = CatBoostClassifier(**BASE, iterations=60, depth=5,
                                                    learning_rate=.1, task_type="GPU")
    results = {}
    for name, model in models.items():
        start = perf_counter()
        model.fit(a, labels)
        seconds = perf_counter()-start
        options = {"thread_count": 1} if isinstance(model, CatBoostClassifier) else {}
        p = model.predict_proba(b, **options)[:, 1]
        results[name] = dict(auc=roc_auc_score(truth, p), fit_s=seconds,
                             batch_1500=latency(lambda: model.predict_proba(b, **options)))
    return dict(churn=profile, numeric=results)


if __name__ == "__main__":
    gpu = "--gpu" in sys.argv
    save(OUT / ("gpu.json" if gpu else "benchmark.json"), run(gpu))
