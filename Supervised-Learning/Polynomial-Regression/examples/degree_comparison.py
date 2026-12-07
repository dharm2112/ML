"""Compare underfitting, good fit, and overfitting across polynomial degrees."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

DATA_DIR = Path(__file__).resolve().parents[1] / "datasets"


def main() -> None:
    """Evaluate degrees 1, 2, 4, and 10 on the Employee Salary dataset."""
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    X_train, y_train = train_df[["experience_years"]], train_df["salary"]
    X_test, y_test = test_df[["experience_years"]], test_df["salary"]

    for degree in (1, 2, 4, 10):
        pipe = Pipeline(
            [
                ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
                ("lr", LinearRegression()),
            ]
        )
        pipe.fit(X_train, y_train)
        train_mse = mean_squared_error(y_train, pipe.predict(X_train))
        test_preds = pipe.predict(X_test)
        test_mse = mean_squared_error(y_test, test_preds)
        test_r2 = r2_score(y_test, test_preds)
        print(
            f"Degree {degree:2d} | Train MSE: {train_mse:14.2f} | "
            f"Test MSE: {test_mse:14.2f} | Test R2: {test_r2:8.5f}"
        )


if __name__ == "__main__":
    main()
