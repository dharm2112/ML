"""Housing, rare events, flower classes and grouped search."""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import (accuracy_score, mean_absolute_error, mean_squared_error,
                             ndcg_score, precision_recall_curve, r2_score)
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from churn import DATA, OUT, metrics, save

BASE = dict(random_state=42, n_jobs=1, verbosity=-1, num_leaves=7,
            min_child_samples=4, n_estimators=60, learning_rate=.06)


def housing():
    def load(part):
        x = pd.read_csv(DATA / f"housing_{part}.csv")
        y = x.pop("price")
        x["space_per_bedroom"] = x.area / x.bedrooms.clip(lower=1)
        x["age_band"] = pd.cut(x.age, [-np.inf, 10, 25, np.inf], ordered=False,
                               labels=["new", "middle", "older"])
        return x, y
    x, y = load("train")
    test, truth = load("test")
    results = {}
    for objective in ["regression", "regression_l1", "huber", "quantile"]:
        model = lgb.LGBMRegressor(**BASE, objective=objective, alpha=.9).fit(x, y)
        pred = model.predict(test)
        results[objective] = dict(mae=mean_absolute_error(truth, pred),
                                  rmse=float(np.sqrt(mean_squared_error(truth, pred))),
                                  r2=r2_score(truth, pred), coverage=float((truth <= pred).mean()))
    return results


def fraud():
    def load(part):
        x = pd.read_csv(DATA / f"fraud_{part}.csv")
        y = x.pop("fraudulent")
        x["channel"] = x.channel.astype("category")
        return x, y
    x, y = load("train")
    a, b = train_test_split(np.arange(len(y)), stratify=y, random_state=42, test_size=.3)
    weight = (y.iloc[a] == 0).sum() / y.iloc[a].sum()
    model = lgb.LGBMClassifier(**BASE, scale_pos_weight=weight).fit(x.iloc[a], y.iloc[a])
    p = model.predict_proba(x.iloc[b])[:, 1]
    precision, recall, cuts = precision_recall_curve(y.iloc[b], p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    threshold = float(cuts[np.argmax(f1[:-1])])
    test, truth = load("test")
    scores = model.predict_proba(test)[:, 1]
    return dict(threshold=threshold, validation_positives=int(y.iloc[b].sum()),
                default=metrics(truth, scores), tuned=metrics(truth, scores, threshold))


def queries(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 6, 3))
    score = x @ np.array([2., 1., -.5]) + rng.normal(0, .2, (n, 6))
    labels = score.argsort(axis=1).argsort(axis=1) // 2
    return x.reshape(-1, 3), labels.ravel(), [6] * n


def ranking():
    x, y, groups = queries(80, 42)
    test, actual, sizes = queries(20, 43)
    model = lgb.LGBMRanker(**BASE, objective="lambdarank", label_gain=[0, 1, 3])
    model.fit(x, y, group=groups)
    predicted = model.predict(test).reshape(len(sizes), 6)
    gains = (2 ** actual - 1).reshape(predicted.shape)
    return dict(ndcg3=ndcg_score(gains, predicted, k=3),
                first_order=np.argsort(-predicted[0]).tolist(), first_labels=actual[:6].tolist())


def multiclass():
    x, y = load_iris(return_X_y=True)
    a, b, labels, actual = train_test_split(x, y, stratify=y, random_state=42)
    results = {}
    for objective in ("multiclass", "multiclassova"):
        model = lgb.LGBMClassifier(**BASE, objective=objective).fit(a, labels)
        results[objective] = accuracy_score(actual, model.predict_proba(b).argmax(axis=1))
    return results


if __name__ == "__main__":
    scores = dict(housing=housing(), fraud=fraud(), ranking=ranking(), iris=multiclass())
    save(OUT / "projects.json", scores)
    print(scores)
