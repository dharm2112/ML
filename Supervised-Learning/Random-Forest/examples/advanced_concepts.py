"""Fold-local feature selection and explicit OOB limitations."""
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score


if __name__ == "__main__":
    X, y = make_classification(n_samples=250, n_features=12, n_informative=4, n_redundant=4, random_state=42)
    pipeline = make_pipeline(SelectFromModel(RandomForestClassifier(n_estimators=40, random_state=42, n_jobs=1), threshold="median"),
                             RandomForestClassifier(n_estimators=60, random_state=42, n_jobs=1))
    scores = cross_val_score(pipeline, X, y, cv=StratifiedKFold(3, shuffle=True, random_state=42), scoring="f1_macro")
    print("Feature selection inside CV, macro F1:", scores.mean())
    forest = RandomForestClassifier(n_estimators=80, oob_score=True, random_state=42, n_jobs=1).fit(X, y)
    print("OOB accuracy on complete numeric data:", forest.oob_score_)
    print("OOB is not a substitute for grouped/time-aware testing or fold-local preprocessing.")
