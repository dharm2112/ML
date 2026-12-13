import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from .config import SEED


def load_split():
    data = load_breast_cancer(as_frame=True)
    # Recode so the positive class is malignant throughout this project.
    y = (data.target == 0).astype(int)
    return train_test_split(data.data, y, stratify=y, random_state=SEED, test_size=0.25)


def validate(frame, columns):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Expected a nonempty DataFrame")
    if frame.columns.has_duplicates or set(frame.columns) != set(columns):
        raise ValueError("Feature names must match the saved schema exactly")
    X = frame.loc[:, columns]
    if any(dtype.kind not in "iuf" for dtype in X.dtypes):
        raise ValueError("Features must be real numeric measurements")
    values = X.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any() or np.isnan(values).all(axis=1).any():
        raise ValueError("Infinity and entirely missing rows are invalid")
    return pd.DataFrame(values, columns=columns, index=X.index)
