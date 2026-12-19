"""Fit six models on exactly the same simulated loan split."""
import sys
from pathlib import Path
from time import perf_counter

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from loan import classifier, data, report

if __name__ == "__main__":
    x, test, y, actual = data()
    params = dict(n_estimators=50, random_state=42)
    models = {
        "AdaBoost": classifier(rounds=50),
        "Random Forest": RandomForestClassifier(**params, n_jobs=1),
        "Gradient Boosting": GradientBoostingClassifier(**params),
        "XGBoost": XGBClassifier(**params, n_jobs=1),
        "LightGBM": LGBMClassifier(**params, n_jobs=1, verbosity=-1),
        "CatBoost": CatBoostClassifier(**params, thread_count=1, verbose=False,
                                      allow_writing_files=False),
    }
    results = {}
    for name, model in models.items():
        start = perf_counter()
        model.fit(x, y)
        elapsed = perf_counter() - start
        results[name] = dict(seconds=elapsed, accuracy=accuracy_score(actual, model.predict(test)),
                             auc=roc_auc_score(actual, model.predict_proba(test)[:, 1]))
        print(name, results[name])
    report("benchmark.json", results)
