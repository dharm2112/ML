import json
import math
import pandas as pd
from .config import DATA, FEATURES, CONTRACTS


def validate(rows):
    if not isinstance(rows, list) or not 1 <= len(rows) <= 500:
        raise ValueError("Supply 1 to 500 records")
    for row in rows:
        if not isinstance(row, dict) or set(row) != set(FEATURES):
            raise ValueError("Incorrect churn fields")
        for name in FEATURES[:-1]:
            v = row[name]
            if v is None:
                continue
            if type(v) not in (int, float) or not 0 <= v <= 1e12 or not math.isfinite(v):
                raise ValueError("Invalid nonnegative measurement")
            if name != "monthly_charge" and v != int(v):
                raise ValueError("Expected whole months and calls")
        if row["contract"] is not None and row["contract"] not in CONTRACTS:
            raise ValueError("Unknown contract")
        if all(v is None for v in row.values()):
            raise ValueError("Empty record")
    frame = pd.DataFrame(rows, columns=FEATURES)
    frame["contract"] = frame.contract.where(frame.contract.notna(), float("nan")).astype(object)
    return frame.astype({name: float for name in FEATURES[:-1]})


def read(name, part):
    targets = {"churn": "churned", "fraud": "fraudulent", "housing": "price"}
    if name not in targets or part not in ("train", "test"):
        raise ValueError("Unknown dataset")
    frame = pd.read_csv(DATA / f"{name}_{part}.csv")
    y = frame.pop(targets[name])
    if y.isna().any() or (name != "housing" and set(y) != {0, 1}):
        raise ValueError("Check training targets")
    if name == "churn":
        frame = validate(json.loads(frame.to_json(orient="records")))
    return frame, y
