import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from .config import CONTRACTS, NUM, SEED
from .data_loader import validate
from .feature_engineering import engineer


def prepare(X):
    frame = engineer(validate(X))
    frame["contract"] = pd.Categorical(frame.contract, categories=CONTRACTS)
    return frame


def build(native=True):
    steps = [("prepare", FunctionTransformer(prepare))]
    if not native:
        encoder = ColumnTransformer([("labels", OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
                                      ["contract"]), ("numeric", "passthrough", NUM + ["calls_per_month"])])
        steps.append(("encode", encoder))
    model = XGBClassifier(enable_categorical=native, tree_method="hist", max_cat_to_onehot=2,
                          n_estimators=50, learning_rate=.1, max_depth=2, random_state=SEED, n_jobs=2)
    return Pipeline(steps + [("model", model)])
