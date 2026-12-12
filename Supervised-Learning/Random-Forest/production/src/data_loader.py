"""Named, typed schemas; missing cells are handled by training-fitted imputers."""
import numpy as np
import pandas as pd

from .config import ROOT, SCHEMAS


def validate_input(frame, schema):
    columns = schema["numeric"] + schema["categorical"]
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Input must be a nonempty pandas DataFrame")
    if frame.columns.has_duplicates or set(frame.columns) != set(columns):
        raise ValueError(f"Expected exactly these feature columns: {columns}")
    result = frame.loc[:, columns].copy()
    for column in schema["numeric"]:
        if not pd.api.types.is_numeric_dtype(result[column]) or pd.api.types.is_bool_dtype(result[column]):
            raise ValueError(f"{column} must be numeric, not strings or booleans")
        values = result[column].to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(values).any():
            raise ValueError(f"{column} contains infinity")
        result[column] = values
    for column in schema["categorical"]:
        nonmissing = result[column].dropna()
        if not nonmissing.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"{column} must contain nonempty strings or missing values")
        result[column] = result[column].astype(object).where(result[column].notna(), np.nan)
    if result.isna().all(axis=1).any():
        raise ValueError("Entirely missing rows are invalid")
    return result


def load_dataset(name="loan", split="train"):
    if name not in SCHEMAS or split not in ("train", "test"):
        raise ValueError("Unknown dataset or split")
    schema = SCHEMAS[name]
    frame = pd.read_csv(ROOT / "datasets" / f"{name}_{split}.csv")
    y = frame.pop(schema["target"])
    if y.isna().any() or not np.isfinite(y).all():
        raise ValueError("Expected finite targets")
    if schema["task"] == "classification" and not y.isin([0, 1]).all():
        raise ValueError("Expected binary 0/1 targets")
    return validate_input(frame, schema), y
