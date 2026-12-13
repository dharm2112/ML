"""Compare four binary models and tune housing SVR on the repository split."""
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR, LinearSVR, NuSVR
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "production"))
from src.config import OUTPUT, GRID
from src.data_loader import load_split
from src.preprocessing import build_pipeline
from src.utils import save_json


def compare():
    X, test, y, target = load_split()
    folds = StratifiedKFold(4, shuffle=True, random_state=42)
    models = {
        "SVM": GridSearchCV(build_pipeline(), GRID, cv=folds, scoring="roc_auc"),
        "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Forest": RandomForestClassifier(n_estimators=80, random_state=42, n_jobs=1),
    }
    results = {}
    for name, model in models.items():
        start = perf_counter()
        model.fit(X, y)
        fitted = perf_counter()
        pred = model.predict(test)
        elapsed = perf_counter() - fitted
        scores = model.decision_function(test) if hasattr(model, "decision_function") else model.predict_proba(test)[:, 1]
        results[name] = dict(report=classification_report(target, pred, output_dict=True, zero_division=0),
                             matrix=confusion_matrix(target, pred).tolist(), auc=float(roc_auc_score(target, scores)))
        print(name, "fit seconds", fitted - start, "predict seconds", elapsed, "AUC", results[name]["auc"])
    random_search = RandomizedSearchCV(build_pipeline(), {"svc__C": np.logspace(-2, 2, 12),
                "svc__gamma": np.logspace(-4, 0, 10)}, n_iter=8, cv=folds, scoring="roc_auc", random_state=42)
    random_search.fit(X, y)
    print("Training-only randomized search", random_search.best_params_, random_search.best_score_)
    return results


def housing():
    source = ROOT.parent / "Elastic-Net" / "datasets"
    train, test = [pd.read_csv(source / name) for name in ("train.csv", "test.csv")]
    y, target = train.pop("price"), test.pop("price")
    folds = KFold(4, shuffle=True, random_state=42)
    results = {}
    for name, estimator, grid in [
        ("LinearSVR", LinearSVR(dual="auto", max_iter=30000, random_state=42), {"linearsvr__C": [1, 10], "linearsvr__epsilon": [0.5, 2]}),
        ("SVR", SVR(), {"svr__kernel": ["linear", "rbf"], "svr__C": [10, 100], "svr__epsilon": [0.5, 2], "svr__gamma": ["scale", 0.05]}),
        ("RBF", SVR(kernel="rbf"), {"svr__C": [10, 100], "svr__epsilon": [0.5, 2]}),
        ("NuSVR", NuSVR(), {"nusvr__C": [10, 100], "nusvr__nu": [0.25, 0.5]}),
    ]:
        search = GridSearchCV(make_pipeline(StandardScaler(), estimator), grid, cv=folds,
                              scoring="neg_mean_absolute_error", error_score="raise").fit(train, y)
        pred = search.predict(test)
        mse = float(mean_squared_error(target, pred))
        results[name] = dict(params=search.best_params_, mae=float(mean_absolute_error(target, pred)),
                             mse=mse, rmse=mse ** 0.5, r2=float(r2_score(target, pred)))
        print(name, results[name])
    return results


if __name__ == "__main__":
    save_json(OUTPUT / "projects.json", dict(classification=compare(), regression=housing()))
