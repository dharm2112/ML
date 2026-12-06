"""Scikit-learn Linear Regression implementation on the Study Hours dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "datasets"


def main() -> None:
    """Train, evaluate, and run sample predictions using Scikit-learn."""
    train_data = pd.read_csv(DATA_DIR / "train.csv")
    test_data = pd.read_csv(DATA_DIR / "test.csv")
    sample_data = pd.read_csv(DATA_DIR / "sample_input.csv")

    X_train = train_data[["study_hours"]]
    y_train = train_data["exam_score"]

    X_test = test_data[["study_hours"]]
    y_test = test_data["exam_score"]

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, predictions)

    print(f"Slope: {model.coef_[0]:.6f}")
    print(f"Intercept: {model.intercept_:.6f}")
    print(f"Test Predictions: {predictions.tolist()}")
    print(f"MAE: {mae:.6f}")
    print(f"MSE: {mse:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R2 Score: {r2:.6f}")

    sample_preds = model.predict(sample_data[["study_hours"]])
    print("Sample Input Predictions:")
    for hours, pred in zip(sample_data["study_hours"], sample_preds):
        print(f"  study_hours={hours} -> predicted_exam_score={pred:.4f}")


if __name__ == "__main__":
    main()
