"""Offline teaching pipeline for simulated outcomes only."""
import json
import logging
from numbers import Real
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, auc,
                             classification_report, confusion_matrix,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
MODEL = ROOT / "production/models/loan.joblib"
FIELDS = ["income", "debt", "history_years"]
SEED = 42


def data():
    rows = np.loadtxt(ROOT / "datasets/loans.csv", delimiter=",", skiprows=1)
    return train_test_split(rows[:, :-1], rows[:, -1].astype(int), test_size=.25,
                            stratify=rows[:, -1], random_state=SEED)


def classifier(depth=1, rounds=40):
    # Before 1.6 the default was real boosting. Select discrete votes explicitly.
    version = tuple(map(int, sklearn.__version__.split(".")[:2]))
    options = {"algorithm": "SAMME"} if version < (1, 6) else {}
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=depth),
                              n_estimators=rounds, random_state=SEED, **options)


def debt_share(x):
    return x[:, 1:2] / x[:, :1]


def pipeline():
    columns = ColumnTransformer([
        ("raw", "passthrough", [0, 1, 2]),
        ("share", FunctionTransformer(debt_share), [0, 1]),
    ])
    return Pipeline([("features", columns), ("ada", classifier())])


def report(name, values):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(values, indent=2, allow_nan=False) + "\n",
                            encoding="utf-8")


def train(path=MODEL):
    x, test, y, actual = data()
    grid = {"ada__estimator__max_depth": [1, 2],
            "ada__estimator__min_samples_leaf": [1, 8],
            "ada__learning_rate": [.3, 1.], "ada__n_estimators": [20, 60]}
    folds = StratifiedKFold(3, shuffle=True, random_state=SEED)
    search = GridSearchCV(pipeline(), grid, cv=folds, scoring="roc_auc", error_score="raise")
    search.fit(x, y)
    model = search.best_estimator_
    pred = model.predict(test)
    score = model.decision_function(test)
    precision, recall, _ = precision_recall_curve(actual, score)
    metrics = dict(best=search.best_params_, cv_auc=search.best_score_,
                   accuracy=accuracy_score(actual, pred), roc_auc=roc_auc_score(actual, score),
                   pr_auc=auc(recall, precision), average_precision=average_precision_score(actual, score),
                   confusion=confusion_matrix(actual, pred).tolist(),
                   classes=classification_report(actual, pred, output_dict=True, zero_division=0),
                   importance=dict(zip(FIELDS + ["debt_share"],
                                       model["ada"].feature_importances_.tolist())))
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(model=model, version=sklearn.__version__, mean=x.mean(axis=0)), path)
    return metrics


def load(path=MODEL):
    bundle = joblib.load(path)  # Only load locally trained, trusted files.
    if bundle["version"] != sklearn.__version__:
        raise ValueError("Retrain with this scikit-learn version")
    return bundle


def predict(bundle, rows):
    start = perf_counter()
    if not isinstance(rows, list) or not 1 <= len(rows) <= 512:
        raise ValueError("Supply 1 to 512 records")
    for row in rows:
        if not isinstance(row, dict) or set(row) != set(FIELDS):
            raise ValueError("Unexpected fields")
        if any(isinstance(v, bool) or not isinstance(v, Real) or
               not 0 <= v <= 1e9 for v in row.values()) or row["income"] < 1:
            raise ValueError("Invalid amount or history")
    x = np.array([[row[k] for k in FIELDS] for row in rows], dtype=float)
    pred = bundle["model"].predict(x)
    logging.info("rows=%d ms=%.2f", len(x), 1000 * (perf_counter() - start))
    if len(x) >= 30:
        logging.info("positive_share=%.3f mean_delta=%s", pred.mean(),
                     (x.mean(axis=0) - bundle["mean"]).round(2))
    return pred.tolist()
