from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from .config import FEATURES, SEED


def engineer(frame):
    return frame.assign(calls_per_month=frame.support_calls / (1 + frame.tenure_months))


def preprocess(numbers, category):
    labels = make_pipeline(SimpleImputer(strategy="most_frequent"),
                           OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    return ColumnTransformer([("numeric", SimpleImputer(strategy="median"), numbers),
                              ("labels", labels, [category])])


def build():
    return Pipeline([("features", FunctionTransformer(engineer)),
                     ("prepare", preprocess(FEATURES[:-1] + ["calls_per_month"], "contract")),
                     ("gb", GradientBoostingClassifier(random_state=SEED))])
