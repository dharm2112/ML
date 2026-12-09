"""Solution script for the 3 practical tasks from the Logistic Regression lesson.

Tasks:
1. Implement sigmoid manually using NumPy.
2. Calculate probability, odds, and log odds for five different values.
3. Train Logistic Regression on a dataset and evaluate it using confusion matrix,
   precision, recall, F1-score, and Log Loss.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    """Task 1: Manual sigmoid implementation using NumPy."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def main() -> None:
    print("=== Task 1: Manual Sigmoid Function ===")
    z_values = np.array([-5.0, -2.0, 0.0, 2.0, 5.0])
    for z, s in zip(z_values, sigmoid(z_values)):
        print(f"z = {z:>5.1f} -> sigmoid(z) = {s:.4f}")

    print("\n=== Task 2: Probability, Odds, and Log Odds (5 Values) ===")
    probs = np.array([0.10, 0.25, 0.50, 0.80, 0.90])
    odds = probs / (1.0 - probs)
    log_odds = np.log(odds)
    for p, o, lo in zip(probs, odds, log_odds):
        print(f"p = {p:.2f} | odds = {o:>6.4f} | log_odds = {lo:>7.4f}")

    print("\n=== Task 3: Train & Evaluate Logistic Regression ===")
    module_dir = Path(__file__).resolve().parents[1]
    train_df = pd.read_csv(module_dir / "datasets" / "train.csv")
    test_df = pd.read_csv(module_dir / "datasets" / "test.csv")

    feature_cols = [c for c in train_df.columns if c != "passed"]
    X_train, y_train = train_df[feature_cols], train_df["passed"]
    X_test, y_test = test_df[feature_cols], test_df["passed"]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
    ])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print(f"Precision : {precision_score(y_test, y_pred):.4f}")
    print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
    print(f"F1-score  : {f1_score(y_test, y_pred):.4f}")
    print(f"Log Loss  : {log_loss(y_test, y_prob):.4f}")


if __name__ == "__main__":
    main()
