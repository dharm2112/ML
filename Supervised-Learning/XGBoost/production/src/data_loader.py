import numpy as np
import pandas as pd
from .config import DATA, CONTRACTS, FIELDS, NUM


def validate(X):
    if set(X.columns) != set(FIELDS) or X.columns.has_duplicates or X.empty:
        raise ValueError("Incorrect columns or empty batch")
    frame = X[FIELDS].copy()
    if frame.isna().all(axis=1).any() or not frame.contract.dropna().isin(CONTRACTS).all():
        raise ValueError("Empty record or unknown contract")
    for name in NUM:
        col = frame[name].astype(float)
        if not col.dropna().between(0, 1e12).all():
            raise ValueError("Numeric value out of bounds")
        if name != "monthly_charge" and (col.dropna() % 1 != 0).any():
            raise ValueError("Counts must be integral")
        frame[name] = col
    return frame


def read(name, part):
    targets = {"housing": "price", "fraud": "fraudulent", "churn": "churned"}
    if name not in targets or part not in ("train", "test"):
        raise ValueError("Unsupported data source")
    X = pd.read_csv(DATA / f"{name}_{part}.csv")
    y = X.pop(targets[name])
    if not np.isfinite(y).all() or (name != "housing" and set(y) != {0, 1}):
        raise ValueError("Unexpected labels")
    return (validate(X) if name == "churn" else X), y
