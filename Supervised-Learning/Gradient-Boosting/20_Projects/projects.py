"""Housing grid search, rare-event threshold selection and churn training."""
from pathlib import Path
import sys
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             precision_recall_curve, mean_pinball_loss)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "21_Production"))
from churn.config import OUT, SEED
from churn.data import read
from churn.metrics import save, report
from churn.pipeline import preprocess
from churn.train import train


def housing():
    X, y = read("housing", "train")
    test, truth = read("housing", "test")
    base = Pipeline([("median", SimpleImputer(strategy="median")),
                     ("gb", GradientBoostingRegressor(random_state=SEED))])
    grid = {"gb__loss": ["squared_error", "absolute_error", "huber"],
            "gb__max_depth": [1, 2], "gb__learning_rate": [.05, .15],
            "gb__n_estimators": [40, 80]}
    search = GridSearchCV(base, grid, scoring="neg_mean_absolute_error", error_score="raise",
                          cv=KFold(3, shuffle=True, random_state=SEED)).fit(X, y)
    result = dict(params=search.best_params_, cv_mae=-float(search.best_score_))
    for name, model in [("baseline", base.fit(X, y)), ("tuned", search.best_estimator_)]:
        pred = model.predict(test)
        mse = float(mean_squared_error(truth, pred))
        result[name] = dict(mae=float(mean_absolute_error(truth, pred)), mse=mse, rmse=mse**.5,
                            r2=float(r2_score(truth, pred)),
                            largest_errors=np.argsort(-np.abs(truth.to_numpy() - pred))[:3].tolist())
    for q in [.1, .9]:
        pred = base.set_params(gb__loss="quantile", gb__alpha=q).fit(X, y).predict(test)
        result[f"pinball_{q}"] = float(mean_pinball_loss(truth, pred, alpha=q))
    return result


def fraud():
    X, y = read("fraud", "train")
    test, truth = read("fraud", "test")
    prep = preprocess(["amount", "transactions_day", "distance_km"], "channel")
    model = Pipeline([("prep", prep), ("gb", GradientBoostingClassifier(
        max_depth=2, min_samples_leaf=5, n_estimators=60, random_state=SEED))])
    folds = StratifiedKFold(3, shuffle=True, random_state=SEED)
    scores = cross_val_predict(model, X, y, cv=folds, method="predict_proba")[:, 1]
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f2 = 5 * precision * recall / np.maximum(4 * precision + recall, 1e-15)
    threshold = thresholds[np.argmax(f2[:-1])]
    p = model.fit(X, y).predict_proba(test)[:, 1]
    return dict(oof_f2=float(f2.max()), default=report(truth, p),
                selected=report(truth, p, threshold))


if __name__ == "__main__":
    results = dict(housing=housing(), fraud=fraud(), churn=train())
    save(OUT / "projects.json", results)
    print("Tuned housing", results["housing"]["tuned"])
    print("Fraud", results["fraud"]["default"]["matrix"], results["fraud"]["selected"]["matrix"])
    print("Churn", results["churn"]["baseline"]["log_loss"], results["churn"]["tuned"]["log_loss"])
