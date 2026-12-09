"""Minimal example: binary classification with Scikit-learn LogisticRegression."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


def main() -> None:
    X = np.array([[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]])
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    print("Predictions :", y_pred)
    print("Probabilities:\n", np.round(y_prob, 4))
    print("Accuracy    :", accuracy_score(y_test, y_pred))
    print("Score()     :", model.score(X_test, y_test))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


if __name__ == "__main__":
    main()
