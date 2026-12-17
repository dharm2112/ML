"""Run after training the churn service. All model selection uses training data."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import (ndcg_score, average_precision_score, mean_absolute_error,
                             mean_squared_error, r2_score, precision_recall_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict, KFold)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from src.config import OUT, SEED
from src.data_loader import read
from src.evaluate import metrics
from src.predict import load
from src.utils import save


def rooms(X):
    return X.assign(area_per_bedroom=X.area / X.bedrooms.clip(lower=1))


def housing():
    X, y = read("housing", "train")
    test, truth = read("housing", "test")
    X, test = rooms(X), rooms(test)
    base = xgb.XGBRegressor(n_jobs=2, random_state=SEED, tree_method="hist")
    search = GridSearchCV(base, {"max_depth": [1, 3], "n_estimators": [40, 100],
                                 "learning_rate": [.05, .15], "reg_lambda": [1, 4]},
                          cv=KFold(3, shuffle=True, random_state=SEED),
                          scoring="neg_mean_absolute_error", error_score="raise").fit(X, y)
    results = {"parameters": search.best_params_, "cv_mae": -float(search.best_score_)}
    for name, m in [("baseline", base.fit(X, y)), ("tuned", search.best_estimator_),
                    ("classic", GradientBoostingRegressor(random_state=SEED).fit(X, y))]:
        p = m.predict(test)
        mse = float(mean_squared_error(truth, p))
        results[name] = dict(mae=float(mean_absolute_error(truth, p)), mse=mse, rmse=mse**.5,
                             r2=float(r2_score(truth, p)), worst=int(np.argmax(abs(truth.to_numpy()-p))))
    return results


def fraud():
    X, y = read("fraud", "train")
    test, truth = read("fraud", "test")
    encoder = ColumnTransformer([("channel", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                                  ["channel"])], remainder="passthrough")
    # Fixed cost ratio keeps the held-out fold's prevalence out of each fit.
    model = Pipeline([("prep", encoder), ("boost", xgb.XGBClassifier(
        scale_pos_weight=10, max_depth=2, n_estimators=45, learning_rate=.1, random_state=SEED, n_jobs=2))])
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    oof = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    precision, recall, cuts = precision_recall_curve(y, oof)
    f2 = 5*precision*recall / np.maximum(4*precision + recall, 1e-12)
    threshold = cuts[np.argmax(f2[:-1])]
    p = model.fit(X, y).predict_proba(test)[:, 1]
    calibrated = CalibratedClassifierCV(model, method="sigmoid", cv=cv).fit(X, y)
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.step(recall, precision, where="post")
    i = np.argmax(f2[:-1])
    ax.scatter(recall[i], precision[i], color="red", label=f"Selected threshold {threshold:.3f}")
    ax.axhline(y.mean(), ls=":", color="gray", label="Prevalence")
    ax.set(title="Fraud · out-of-fold training scores", xlabel="Recall", ylabel="Precision")
    ax.legend()
    (OUT / "visualizations").mkdir(exist_ok=True, parents=True)
    fig.savefig(OUT / "visualizations" / "fraud.png", dpi=140)
    return dict(default=metrics(truth, p), selected=metrics(truth, p, threshold),
                calibrated=metrics(truth, calibrated.predict_proba(test)[:, 1]))


def ranking_data(n_queries=70):
    rng = np.random.default_rng(SEED)
    # Each query has eight candidate products. Relevance includes unobserved noise.
    X = rng.uniform(size=(n_queries, 8, 3))
    utility = X[:, :, 0]*2 + X[:, :, 1] - X[:, :, 2] + rng.normal(0, .25, (n_queries, 8))
    y = np.argsort(np.argsort(utility, axis=1), axis=1) >= 6
    return X.reshape(-1, 3), y.astype(int).ravel(), np.repeat(np.arange(n_queries), 8)


def ranking():
    X, y, qid = ranking_data()
    train = qid < 50
    results = {}
    for obj in ["rank:pairwise", "rank:ndcg", "rank:map"]:
        model = xgb.XGBRanker(objective=obj, n_estimators=40, max_depth=3, learning_rate=.1,
                              n_jobs=2, random_state=SEED)
        model.fit(X[train], y[train], qid=qid[train])
        scores = model.predict(X[~train]).reshape(-1, 8)
        labels = y[~train].reshape(-1, 8)
        results[obj] = dict(ndcg_at_3=float(ndcg_score(labels, scores, k=3)),
                            map=float(np.mean([average_precision_score(a, b)
                                               for a, b in zip(labels, scores)])))
    return results


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    results = dict(housing=housing(), fraud=fraud(), ranking=ranking(), churn=load()[1]["results"])
    save(OUT / "projects.json", results)
    print(results["housing"], results["ranking"])
    print([(k, v["threshold"], v["confusion"]) for k, v in results["fraud"].items()])
