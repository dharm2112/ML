"""Offline classification, housing regression, metric comparison and tuning."""
from pathlib import Path
import sys

import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "production"))
from src.preprocessing import build_pipeline


def classification_projects():
    for name, data in [("Iris", load_iris()), ("Breast Cancer", load_breast_cancer())]:
        X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, stratify=data.target, random_state=42)
        cv = StratifiedKFold(5, shuffle=True, random_state=42)
        grid = {"knn__n_neighbors": [1, 3, 5, 9, 15], "knn__weights": ["uniform", "distance"], "knn__p": [1, 2]}
        search = GridSearchCV(build_pipeline(), grid, cv=cv, scoring="f1_macro", error_score="raise").fit(X_train, y_train)
        print(name, "best parameters:", search.best_params_)
        print(classification_report(y_test, search.predict(X_test), target_names=data.target_names, zero_division=0))
        randomized = RandomizedSearchCV(build_pipeline(), grid, n_iter=8, cv=cv, scoring="f1_macro", random_state=42, error_score="raise").fit(X_train, y_train)
        print("RandomizedSearchCV training CV F1:", randomized.best_score_)
        for metric in ["euclidean", "manhattan", "chebyshev", "cosine"]:
            scores = cross_val_score(build_pipeline(metric=metric, algorithm="brute"), X_train, y_train, cv=cv, scoring="f1_macro")
            print(metric, "CV F1 mean/std:", scores.mean(), scores.std())
        baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X_train, y_train)
        print("Test accuracy KNN / Logistic:", accuracy_score(y_test, search.predict(X_test)), baseline.score(X_test, y_test))


def housing_project():
    train = pd.read_csv(ROOT / "datasets" / "housing_train.csv")
    test = pd.read_csv(ROOT / "datasets" / "housing_test.csv")
    X, y = train.drop(columns="price"), train["price"]
    search = GridSearchCV(build_pipeline("regression"), {"knn__n_neighbors": [3, 5, 9], "knn__weights": ["uniform", "distance"]}, cv=5, scoring="neg_mean_absolute_error").fit(X, y)
    predicted = search.predict(test.drop(columns="price"))
    print("Housing best parameters:", search.best_params_)
    print("MAE:", mean_absolute_error(test.price, predicted), "MSE:", mean_squared_error(test.price, predicted), "R2:", r2_score(test.price, predicted))


if __name__ == "__main__":
    classification_projects()
    housing_project()
