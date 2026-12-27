"""Append a bounded batch, refit OPTICS and measure changes to old rows."""
import logging
from time import perf_counter
from typing import Annotated

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
import sklearn
from sklearn.base import clone
from sklearn.metrics import adjusted_rand_score

from segments import MODEL, FIELDS


class Customer(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    income_k: float = Field(ge=0, le=100000)
    spending_score: float = Field(ge=1, le=100)


Batch = Annotated[list[Customer], Field(min_length=1, max_length=100)]
validator = TypeAdapter(Batch)


class Service:
    def __init__(self, path=MODEL):
        self.bundle = joblib.load(path)  # Load only a trusted local bundle.
        if self.bundle["sklearn"] != sklearn.__version__ or self.bundle["version"] != "optics-v1":
            raise ValueError("Incompatible reference. Retrain locally.")

    def score(self, rows):
        start = perf_counter()
        records = validator.validate_python(rows)
        frame = pd.DataFrame([r.model_dump() for r in records], columns=FIELDS)
        batch = self.bundle["prep"].transform(frame)
        ref, original = self.bundle["reference"], self.bundle["model"]
        fitted = clone(original).fit(np.vstack([ref, batch]))
        old, new = fitted.labels_[:len(ref)], fitted.labels_[len(ref):]
        agreement = adjusted_rand_score(original.labels_, old)
        changed = float(np.mean((old == -1) != (original.labels_ == -1)))
        logging.getLogger("uvicorn.error").info("rows=%d ms=%.2f ari=%.3f", len(new),
                                                1000*(perf_counter()-start), agreement)
        return dict(version=self.bundle["version"], mode="batch refit", clusters=new.tolist(),
                    reference_ari=agreement, reference_noise_switch_rate=changed,
                    batch_noise_fraction=float(np.mean(new == -1)), review=bool(agreement < .8))


if __name__ == "__main__":
    print(Service().score([dict(income_k=80, spending_score=85)]))
