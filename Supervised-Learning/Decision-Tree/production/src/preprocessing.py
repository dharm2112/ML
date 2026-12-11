"""Mixed numeric/categorical preprocessing learned inside each CV fold."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from .config import SEED


def build_pipeline(schema, **tree_params):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True))])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="__missing__", keep_empty_features=True)),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric, schema["numeric"]),
        ("categorical", categorical, schema["categorical"]),
    ])
    return Pipeline([("preprocess", preprocessing), ("tree", DecisionTreeClassifier(random_state=SEED, **tree_params))])
