"""Offline Iris data and strict inference schema validation."""
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from .config import FEATURES, SEED


def validate_input(frame, columns=FEATURES):
    """Allow missing cells for imputation; reject ambiguous or invalid schemas."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Input must be a nonempty pandas DataFrame")
    if frame.columns.has_duplicates or set(frame.columns) != set(columns):
        raise ValueError(f"Expected exactly these features: {columns}")
    frame = frame.loc[:, columns].copy()
    if any(not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype) for dtype in frame.dtypes):
        raise ValueError("Features must have numeric dtypes")
    values = frame.to_numpy(dtype=float)
    if np.isinf(values).any() or np.isnan(values).all(axis=1).any():
        raise ValueError("Infinite values and entirely missing rows are invalid")
    return frame


def load_split():
    data = load_iris()
    X = pd.DataFrame(data.data, columns=FEATURES)
    return train_test_split(X, data.target, test_size=0.25, random_state=SEED, stratify=data.target)
