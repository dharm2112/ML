from functools import lru_cache
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from segments import MODEL, infer

app = FastAPI(title="GMM customer profiles")


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    days_since: int = Field(ge=0, le=100000)
    orders: int = Field(gt=0, le=10000000)
    total: float = Field(ge=0, le=1e12)


@lru_cache
def load():
    if not MODEL.exists():
        raise HTTPException(503, "Train the pipeline first")
    return joblib.load(MODEL)


@app.get("/health")
def health():
    load()
    return {"model": MODEL.stem}


@app.post("/cluster")
def cluster(profile: Profile):
    p, score = infer(load(), pd.DataFrame([profile.model_dump()]))
    return dict(component=int(p[0].argmax()), probabilities=p[0].tolist(),
                log_density=float(score[0]), model=MODEL.stem)
