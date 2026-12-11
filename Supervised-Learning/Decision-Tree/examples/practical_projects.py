"""Offline Iris, Breast Cancer, synthetic loan/churn and housing projects."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, log_loss, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "production"))
from src.config import SCHEMAS
from src.data_loader import load_dataset
from src.preprocessing import build_pipeline


def numeric_classification():
    cv = StratifiedKFold(4, shuffle=True, random_state=42)
    for name, data in [("Iris", load_iris()), ("Breast Cancer", load_breast_cancer())]:
        X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, stratify=data.target, random_state=42)
        grid = {"criterion": ["gini", "entropy"], "max_depth": [2, 4, None], "min_samples_leaf": [1, 5]}
        search = GridSearchCV(DecisionTreeClassifier(random_state=42), grid, cv=cv, scoring="f1_macro", error_score="raise").fit(X_train, y_train)
        randomized = RandomizedSearchCV(DecisionTreeClassifier(random_state=42), grid, n_iter=6, cv=cv, scoring="f1_macro", random_state=42, error_score="raise").fit(X_train, y_train)
        print(name, "grid best:", search.best_params_, "randomized CV F1:", randomized.best_score_)
        print(classification_report(y_test, search.predict(X_test), target_names=data.target_names, zero_division=0))
        proba = search.predict_proba(X_test)
        auc = roc_auc_score(y_test, proba[:, 1]) if len(data.target_names) == 2 else roc_auc_score(y_test, proba, multi_class="ovr")
        print("ROC-AUC:", auc, "log loss:", log_loss(y_test, proba))
        for criterion in ["gini", "entropy"]:
            model = DecisionTreeClassifier(criterion=criterion, max_depth=4, random_state=42)
            print(criterion, "training CV macro F1:", cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro").mean())
        baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X_train, y_train)
        print("Test accuracy tree / logistic:", search.best_estimator_.score(X_test, y_test), baseline.score(X_test, y_test))


def mixed_classification():
    for name in ["loan", "churn"]:
        X, y = load_dataset(name, "train")
        X_test, y_test = load_dataset(name, "test")
        search = GridSearchCV(build_pipeline(SCHEMAS[name]), {"tree__max_depth": [2, 4, None], "tree__min_samples_leaf": [3, 10]}, cv=4, scoring="f1_macro", error_score="raise").fit(X, y)
        print("SYNTHETIC", name, search.best_params_)
        print(classification_report(y_test, search.predict(X_test), zero_division=0))


def housing_regression():
    train = pd.read_csv(ROOT / "datasets" / "housing_train.csv")
    test = pd.read_csv(ROOT / "datasets" / "housing_test.csv")
    pipeline = make_pipeline(SimpleImputer(strategy="median"), DecisionTreeRegressor(random_state=42))
    search = GridSearchCV(pipeline, {"decisiontreeregressor__criterion": ["squared_error", "absolute_error"],
                                  "decisiontreeregressor__max_depth": [2, 4, None],
                                  "decisiontreeregressor__min_samples_leaf": [2, 5]}, cv=4, scoring="neg_mean_absolute_error").fit(train.drop(columns="price"), train.price)
    predicted = search.predict(test.drop(columns="price"))
    mse = mean_squared_error(test.price, predicted)
    print("Housing:", search.best_params_, "MAE:", mean_absolute_error(test.price, predicted),
          "MSE:", mse, "RMSE:", np.sqrt(mse), "R2:", r2_score(test.price, predicted))


if __name__ == "__main__":
    numeric_classification()
    mixed_classification()
    housing_regression()
