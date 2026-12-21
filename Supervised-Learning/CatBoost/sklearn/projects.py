"""Three estimator tasks and a grouped ranking exercise."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor, CatBoostRanker, Pool
from sklearn.datasets import load_iris
from sklearn.metrics import (accuracy_score, mean_absolute_error, mean_squared_error,
                             ndcg_score, precision_recall_curve, r2_score)
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from churn import BASE, DATA, OUT, metrics, save

CONFIG = dict(**BASE, iterations=100, learning_rate=.08, depth=4)


def housing():
    def read(part):
        x = pd.read_csv(DATA / f"housing_{part}.csv")
        y = x.pop("price")
        x["space_per_bedroom"] = x.area / x.bedrooms.clip(lower=1)
        x["age_band"] = pd.cut(x.age, [-np.inf, 10, 25, np.inf],
                               labels=["new", "middle", "older"]).astype(str)
        return x, y

    x, y = read("train")
    test, truth = read("test")
    model = CatBoostRegressor(**CONFIG, loss_function="RMSE", cat_features=["age_band"])
    model.fit(x, y)
    pred = model.predict(test)
    mse = mean_squared_error(truth, pred)
    return dict(mae=mean_absolute_error(truth, pred), mse=mse, rmse=float(np.sqrt(mse)),
                r2=r2_score(truth, pred), worst_row=int(np.argmax(np.abs(truth.to_numpy()-pred))))


def fraud():
    def read(part):
        x = pd.read_csv(DATA / f"fraud_{part}.csv")
        y = x.pop("fraudulent")
        x["channel"] = x.channel.fillna("__missing__").astype(str)
        return x, y

    x, y = read("train")
    a, b = train_test_split(np.arange(len(y)), test_size=.3, random_state=42, stratify=y)
    ratio = float((y.iloc[a] == 0).sum()/y.iloc[a].sum())
    model = CatBoostClassifier(**CONFIG, cat_features=["channel"], class_weights=[1, ratio])
    model.fit(x.iloc[a], y.iloc[a])
    scores = model.predict_proba(x.iloc[b])[:, 1]
    precision, recall, cuts = precision_recall_curve(y.iloc[b], scores)
    f1 = 2*precision*recall / np.maximum(precision+recall, 1e-12)
    threshold = float(cuts[np.argmax(f1[:-1])])
    test, truth = read("test")
    p = model.predict_proba(test)[:, 1]
    return dict(threshold=threshold, weight=ratio, validation_positives=int(y.iloc[b].sum()),
                default=metrics(truth, p), tuned=metrics(truth, p, threshold))


def multiclass():
    x, y = load_iris(return_X_y=True)
    a, b, labels, truth = train_test_split(x, y, random_state=42, stratify=y)
    model = CatBoostClassifier(**CONFIG, loss_function="MultiClass").fit(a, labels)
    p = model.predict_proba(b)
    return dict(accuracy=accuracy_score(truth, p.argmax(axis=1)), first=p[0].tolist())


def ranking():
    def queries(n, seed):
        x = np.random.default_rng(seed).normal(size=(n, 5, 3))
        y = (x @ np.array([2., 1., -.5])).argsort(axis=1).argsort(axis=1)
        return Pool(x.reshape(-1, 3), y.ravel(), group_id=np.repeat(np.arange(n), 5)), y

    train, _ = queries(60, 42)
    test, grades = queries(20, 43)
    model = CatBoostRanker(**CONFIG, loss_function="QueryRMSE").fit(train)
    return float(ndcg_score(grades, model.predict(test).reshape(-1, 5), k=3))


if __name__ == "__main__":
    report = dict(housing=housing(), fraud=fraud(), iris=multiclass(), ndcg3=ranking())
    save(OUT / "projects.json", report)
    print(report)
