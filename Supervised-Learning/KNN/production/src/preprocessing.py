"""Fit all preprocessing inside cross-validation to prevent leakage."""
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(task="classification", **params):
    if task not in ("classification", "regression"):
        raise ValueError("task must be classification or regression")
    estimator = KNeighborsClassifier if task == "classification" else KNeighborsRegressor
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("knn", estimator(**params)),
    ])
