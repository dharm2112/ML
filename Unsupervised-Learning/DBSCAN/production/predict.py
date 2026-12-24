import logging
from time import perf_counter
from typing import Annotated

import joblib
from scipy.spatial.distance import cdist
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
import sklearn

from segments import MODEL, FIELDS


class Customer(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    income_k: float = Field(ge=0, le=100000)
    spending_score: float = Field(ge=1, le=100)


Batch = Annotated[list[Customer], Field(min_length=1, max_length=512)]
validator = TypeAdapter(Batch)



def assign(x, bundle):
    """Nearest frozen core within eps. Ties use first stored core."""
    if not len(bundle["cores"]):
        return np.full(len(x), -1), [None]*len(x), [False]*len(x)
    labels, nearest, ambiguous = [], [], []
    for start in range(0, len(x), 64):
        d = cdist(x[start:start+64], bundle["cores"])
        for row in d:
            j = row.argmin()
            hits = bundle["core_labels"][row <= bundle["eps"]]
            labels.append(bundle["core_labels"][j] if hits.size else -1)
            nearest.append(float(row[j]))
            ambiguous.append(len(np.unique(hits)) > 1)
    return np.array(labels), nearest, ambiguous


def shares(labels, k):
    # Slot zero holds noise. Slot j+1 represents cluster j.
    return np.bincount(labels+1, minlength=k+1)/len(labels)


class Service:
    def __init__(self, path=MODEL):
        self.bundle = joblib.load(path)  # Trusted local models only.
        if self.bundle["sklearn"] != sklearn.__version__ or self.bundle["version"] != "dbscan-v1":
            raise ValueError("Incompatible artifact. Retrain locally.")

    def score(self, rows):
        start = perf_counter()
        records = validator.validate_python(rows)
        frame = pd.DataFrame([r.model_dump() for r in records], columns=FIELDS)
        x = self.bundle["prep"].transform(frame)
        labels, nearest, ambiguous = assign(x, self.bundle)
        mix = shares(labels, self.bundle["k"])
        tv = float(np.abs(mix-self.bundle["shares"]).sum()/2)
        monitor = dict(noise_fraction=float(mix[0]), cluster_shares=mix[1:].tolist(),
                       total_variation=tv, alert=len(x) >= 50 and tv > .2)
        logging.getLogger("uvicorn.error").info("rows=%d latency_ms=%.2f tv=%.3f",
                                                len(x), 1000*(perf_counter()-start), tv)
        return dict(version=self.bundle["version"], assignment="nearest frozen core",
                    clusters=labels.tolist(), nearest_distance=nearest,
                    ambiguous=ambiguous, monitoring=monitor)


if __name__ == "__main__":
    print(Service().score([dict(income_k=80, spending_score=85)]))
