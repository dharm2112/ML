"""Leakage-safe preprocessing; trees need encoding/imputation, not scaling."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from .config import SEED


def build_pipeline(schema, **forest_params):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True))])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="__missing__", keep_empty_features=True)),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([("numeric", numeric, schema["numeric"]), ("categorical", categorical, schema["categorical"])])
    cls = RandomForestClassifier if schema["task"] == "classification" else RandomForestRegressor
    defaults = dict(n_estimators=60, random_state=SEED, n_jobs=1)
    defaults.update(forest_params)
    return Pipeline([("preprocess", preprocessor), ("forest", cls(**defaults))])
