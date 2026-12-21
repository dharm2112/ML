"""Train once, reload native trees and score validated batches."""
import json
import logging
from pathlib import Path
from time import perf_counter
from typing import Literal

import catboost
from catboost import CatBoostClassifier, Pool
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from typing_extensions import Annotated
from sklearn.metrics import (average_precision_score, confusion_matrix, log_loss,
                             roc_auc_score, precision_recall_curve, auc)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
OUT = ROOT / "outputs"
MODEL = ROOT / "production/models/cat-churn-v1"
FEATURES = ["tenure_months", "monthly_charge", "support_calls", "contract"]
BASE = dict(random_seed=42, verbose=False, allow_writing_files=False, thread_count=1)
PARAMS = dict(**BASE, loss_function="Logloss", eval_metric="Logloss", depth=4,
              learning_rate=.06, boosting_type="Ordered", cat_features=["contract"])


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    tenure_months: float | None = Field(ge=0, le=1200)
    monthly_charge: float | None = Field(ge=0, le=1e6)
    support_calls: float | None = Field(ge=0, le=100000, multiple_of=1)
    contract: Literal["monthly", "annual", "two_year"] | None


Batch = Annotated[list[Customer], Field(min_length=1, max_length=256)]


def save(path, values):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf8")


def features(frame):
    x = frame[FEATURES].copy()
    x[FEATURES[:3]] = x[FEATURES[:3]].astype(float)
    x["contract"] = x.contract.fillna("__missing__").astype(str)
    return x


def metrics(y, p, threshold=.5):
    precision, recall, _ = precision_recall_curve(y, p)
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    pred = p >= threshold
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return dict(accuracy=accuracy_score(y, pred), precision=pr, recall=rc, f1=f1, log_loss=log_loss(y, p), auc=roc_auc_score(y, p),
                pr_auc=auc(recall, precision), ap=average_precision_score(y, p),
                confusion=confusion_matrix(y, p >= threshold).tolist())


def train(folder=MODEL):
    df = pd.read_csv(DATA / "churn_train.csv")
    x, y = features(df), df.churned
    a, b = train_test_split(np.arange(len(y)), stratify=y, random_state=42)
    pilot = CatBoostClassifier(**PARAMS, iterations=250)
    pilot.fit(x.iloc[a], y.iloc[a], eval_set=(x.iloc[b], y.iloc[b]),
              early_stopping_rounds=20, use_best_model=True)
    rounds = pilot.get_best_iteration() + 1
    model = CatBoostClassifier(**PARAMS, iterations=rounds).fit(x, y)
    meta = dict(version=catboost.__version__, rounds=rounds,
                monthly=float((x.contract == "monthly").mean()), prevalence=float(y.mean()),
                missing=float(df[FEATURES].isna().to_numpy().mean()))
    save(folder / "metadata.json", meta)
    model.save_model(str(folder / "trees.cbm"))
    test = pd.read_csv(DATA / "churn_test.csv")
    xt = features(test)
    pool = Pool(xt, test.churned, cat_features=["contract"])
    p = model.predict_proba(pool)[:, 1]
    raw = model.predict(pool, prediction_type="RawFormulaVal")
    shap = model.get_feature_importance(pool, type="ShapValues", thread_count=1)
    np.testing.assert_allclose(shap.sum(axis=1), raw, atol=1e-7)
    importance = {kind: model.get_feature_importance(pool, type=kind, thread_count=1).tolist()
                  for kind in ("PredictionValuesChange", "LossFunctionChange")}
    return dict(**metrics(test.churned, p), **meta, history=pilot.get_evals_result(),
                first_shap=dict(zip(FEATURES + ["base"], shap[0].tolist())),
                first_logit=float(raw[0]), mean_abs_shap=np.abs(shap[:, :-1]).mean(0).tolist(),
                importance=importance, worst_test_row=int(np.argmax(np.abs(test.churned.to_numpy()-p))))


class Predictor:
    def __init__(self, folder=MODEL):
        self.meta = json.loads((folder / "metadata.json").read_text(encoding="utf8"))
        self.model = CatBoostClassifier()
        self.model.load_model(str(folder / "trees.cbm"))
        if self.model.feature_names_ != FEATURES or self.meta["version"] != catboost.__version__:
            raise ValueError("Retrain with matching schema and CatBoost version")

    def predict(self, rows):
        start = perf_counter()
        records = TypeAdapter(Batch).validate_python(rows)
        x = features(pd.DataFrame([row.model_dump() for row in records]))
        p = self.model.predict_proba(x, thread_count=1)[:, 1]
        logging.getLogger("uvicorn.error").info("rows=%d latency_ms=%.2f", len(x),
                                                1000 * (perf_counter() - start))
        if len(x) >= 30:
            logging.getLogger("uvicorn.error").info(
                "monthly_delta=%.3f missing_delta=%.3f score_minus_prevalence=%.3f",
                (x.contract == "monthly").mean() - self.meta["monthly"],
                x.replace("__missing__", np.nan).isna().to_numpy().mean() - self.meta["missing"], p.mean() - self.meta["prevalence"])
        return p.tolist()


if __name__ == "__main__":
    result = train()
    save(OUT / "churn.json", result)
    print(result["rounds"], result["auc"], result["confusion"])
