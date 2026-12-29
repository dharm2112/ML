from functools import lru_cache
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from segments import MODEL, predict

app = FastAPI(title="Customer segments")


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    days_since: int = Field(ge=0)
    orders: int = Field(gt=0)
    total: float = Field(ge=0)


@lru_cache
def load():
    if not MODEL.exists():
        raise HTTPException(503, "Run production/train.py first")
    return joblib.load(MODEL)


@app.get("/health")
def health():
    load()
    return {"model": MODEL.stem}


@app.post("/cluster")
def cluster(customer: Customer):
    labels, strengths = predict(load(), pd.DataFrame([customer.model_dump()]))
    return {"segment": int(labels[0]), "strength": float(strengths[0]), "model": MODEL.stem}
