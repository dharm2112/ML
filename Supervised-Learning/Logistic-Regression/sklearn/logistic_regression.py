"""Scikit-learn Logistic Regression: Binary, Pipeline + GridSearchCV, and Multiclass."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def run_simple_binary_example() -> None:
    """Run the 1D study-hours binary classification example."""
    print("=== 1. Simple 1D Binary Classification ===")
    X = np.array([[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]])
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LogisticRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    print("Predictions  :", y_pred)
    print("Probabilities:\n", np.round(y_prob, 4))
    print("Accuracy     :", accuracy_score(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


def run_breast_cancer_pipeline() -> None:
    """Run leak-free Pipeline on Scikit-learn Breast Cancer dataset."""
    print("\n=== 2. Production-Style Pipeline (Breast Cancer Dataset) ===")
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
    )

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)

    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Log Loss : {log_loss(y_test, y_prob):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_test, y_prob[:, 1]):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


def run_student_gridsearch() -> None:
    """Tune C and L1/L2 penalty on the Student Pass dataset via GridSearchCV."""
    print("\n=== 3. GridSearchCV on Student Pass Dataset ===")
    module_dir = Path(__file__).resolve().parents[1]
    train_df = pd.read_csv(module_dir / "datasets" / "train.csv")
    test_df = pd.read_csv(module_dir / "datasets" / "test.csv")

    feature_cols = [c for c in train_df.columns if c != "passed"]
    X_train, y_train = train_df[feature_cols], train_df["passed"]
    X_test, y_test = test_df[feature_cols], test_df["passed"]

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(solver="liblinear", max_iter=2000, random_state=42),
        ),
    ])
    param_grid = {
        "classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0],
        "classifier__penalty": ["l1", "l2"],
    }
    search = GridSearchCV(pipe, param_grid=param_grid, cv=5, scoring="neg_log_loss")
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)

    print("Best Params  :", search.best_params_)
    print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Test Log Loss: {log_loss(y_test, y_prob):.4f}")
    print(f"Test ROC-AUC : {roc_auc_score(y_test, y_prob[:, 1]):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Fail (0)", "Pass (1)"]))


def run_multiclass_softmax() -> None:
    """Demonstrate Multiclass (Softmax) Logistic Regression on Iris dataset."""
    print("=== 4. Multiclass Logistic Regression (Softmax on Iris) ===")
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
    )
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)
    print(f"Iris Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Iris Test Log Loss: {log_loss(y_test, y_prob):.4f}")
    print("Sample predicted probabilities (first 3 rows):\n", np.round(y_prob[:3], 4))


def main() -> None:
    """Run all Scikit-learn Logistic Regression demonstrations."""
    run_simple_binary_example()
    run_breast_cancer_pipeline()
    run_student_gridsearch()
    run_multiclass_softmax()


if __name__ == "__main__":
    main()
