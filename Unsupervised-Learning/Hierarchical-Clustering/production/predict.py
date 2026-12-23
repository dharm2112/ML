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


def monitor(labels, distances, bundle):
    baseline = bundle["shares"]
    shares = np.bincount(labels, minlength=len(baseline))/len(labels)
    tv = float(np.abs(shares-baseline).sum()/2)
    far = float((distances > bundle["radius95"]).mean())
    return dict(shares=shares.tolist(), total_variation=tv, far_fraction=far,
                alert=len(labels) >= 50 and (tv > .2 or far > .2))


class Service:
    def __init__(self, path=MODEL):
        self.bundle = joblib.load(path)  # Trusted local artifacts only.
        if self.bundle["sklearn"] != sklearn.__version__ or self.bundle["version"] != "ward-v1":
            raise ValueError("Incompatible artifact. Retrain this version.")

    def score(self, rows):
        start = perf_counter()
        records = validator.validate_python(rows)
        x = pd.DataFrame([r.model_dump() for r in records], columns=FIELDS)
        matrix = cdist(self.bundle["prep"].transform(x), self.bundle["centers"])
        labels, distances = matrix.argmin(axis=1), matrix.min(axis=1)
        drift = monitor(labels, distances, self.bundle)
        logging.getLogger("uvicorn.error").info("rows=%d ms=%.2f alert=%s", len(x),
                                                (perf_counter()-start)*1000, drift["alert"])
        return dict(version=self.bundle["version"], assignment="nearest Ward centroid", clusters=labels.tolist(),
                    distances=distances.tolist(), monitoring=drift)


if __name__ == "__main__":
    print(Service().score([dict(income_k=80, spending_score=85)]))
