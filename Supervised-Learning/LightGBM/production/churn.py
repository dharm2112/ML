"""Train once, reload native trees and score validated batches."""
import json
import logging
from pathlib import Path
from time import perf_counter
from typing import Literal

import lightgbm as lgb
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
MODEL = ROOT / "production/models/churn-v1"
CATEGORIES = ["monthly", "annual", "two_year"]
FEATURES = ["tenure_months", "monthly_charge", "support_calls", "contract"]
PARAMS = dict(objective="binary", metric="binary_logloss", num_leaves=7,
              learning_rate=.05, min_data_in_leaf=12, lambda_l2=1.,
              seed=42, num_threads=1, verbosity=-1)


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
    x["contract"] = pd.Categorical(x.contract, categories=CATEGORIES)
    return x


def metrics(y, p, threshold=.5):
    precision, recall, _ = precision_recall_curve(y, p)
    return dict(log_loss=log_loss(y, p), auc=roc_auc_score(y, p),
                pr_auc=auc(recall, precision), ap=average_precision_score(y, p),
                confusion=confusion_matrix(y, p >= threshold).tolist())


def train(folder=MODEL):
    df = pd.read_csv(DATA / "churn_train.csv")
    x, y = features(df), df.churned
    a, b = train_test_split(np.arange(len(y)), stratify=y, random_state=42)
    fit = lgb.Dataset(x.iloc[a], y.iloc[a])
    valid = lgb.Dataset(x.iloc[b], y.iloc[b], reference=fit)
    history = {}
    pilot = lgb.train(PARAMS, fit, 200, valid_sets=[fit, valid], valid_names=["fit", "validation"],
                      callbacks=[lgb.record_evaluation(history), lgb.early_stopping(15, verbose=False)])
    model = lgb.train(PARAMS, lgb.Dataset(x, y), pilot.best_iteration)
    meta = dict(version=lgb.__version__, rounds=pilot.best_iteration,
                monthly=float((x.contract == "monthly").mean()), prevalence=float(y.mean()),
                missing=float(x.isna().to_numpy().mean()))
    save(folder / "metadata.json", meta)
    model.save_model(str(folder / "trees.txt"))
    test = pd.read_csv(DATA / "churn_test.csv")
    xt = features(test)
    p = model.predict(xt, num_threads=1)
    contributions = model.predict(xt, pred_contrib=True, num_threads=1)
    raw = model.predict(xt, raw_score=True, num_threads=1)
    np.testing.assert_allclose(contributions.sum(axis=1), raw, atol=1e-8)
    return dict(**metrics(test.churned, p), **meta, history=history,
                first_shap=dict(zip(FEATURES + ["base"], contributions[0].tolist())),
                first_logit=float(raw[0]), mean_abs_shap=np.abs(contributions[:, :-1]).mean(0).tolist(),
                gain=model.feature_importance("gain").tolist(),
                worst_test_row=int(np.argmax(np.abs(test.churned.to_numpy() - p))))


class Predictor:
    def __init__(self, folder=MODEL):
        self.meta = json.loads((folder / "metadata.json").read_text(encoding="utf8"))
        self.model = lgb.Booster(model_file=str(folder / "trees.txt"))
        if self.model.feature_name() != FEATURES or self.meta["version"] != lgb.__version__:
            raise ValueError("Retrain with matching schema and LightGBM version")

    def predict(self, rows):
        start = perf_counter()
        records = TypeAdapter(Batch).validate_python(rows)
        x = features(pd.DataFrame([row.model_dump() for row in records]))
        p = self.model.predict(x, num_threads=1)
        logging.getLogger("uvicorn.error").info("rows=%d latency_ms=%.2f", len(x),
                                                1000 * (perf_counter() - start))
        if len(x) >= 30:
            logging.getLogger("uvicorn.error").info(
                "monthly_delta=%.3f missing_delta=%.3f score_minus_prevalence=%.3f",
                (x.contract == "monthly").mean() - self.meta["monthly"],
                x.isna().to_numpy().mean() - self.meta["missing"], p.mean() - self.meta["prevalence"])
        return p.tolist()


if __name__ == "__main__":
    result = train()
    save(OUT / "churn.json", result)
    print(result["rounds"], result["auc"], result["confusion"])
