"""Scikit-learn Ridge Regression: OLS vs. Ridge, Alpha Sweep, and GridSearchCV."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    module_dir = Path(__file__).resolve().parents[1]
    train_df = pd.read_csv(module_dir / "datasets" / "train.csv")
    test_df = pd.read_csv(module_dir / "datasets" / "test.csv")

    feature_cols = [c for c in train_df.columns if c != "price"]
    X_train, y_train = train_df[feature_cols], train_df["price"]
    X_test, y_test = test_df[feature_cols], test_df["price"]

    # 1. Baseline OLS (LinearRegression)
    ols_pipe = Pipeline([("scaler", StandardScaler()), ("regressor", LinearRegression())])
    ols_pipe.fit(X_train, y_train)
    ols_pred = ols_pipe.predict(X_test)
    print(
        f"OLS Baseline | MSE: {mean_squared_error(y_test, ols_pred):.4f} "
        f"| R2: {r2_score(y_test, ols_pred):.4f}"
    )

    # 2. Alpha sweep with Ridge
    print("\n--- Ridge Alpha Sweep ---")
    for alpha in [0.01, 0.1, 1.0, 10.0, 100.0]:
        pipe = Pipeline([("scaler", StandardScaler()), ("regressor", Ridge(alpha=alpha))])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        r2 = r2_score(y_test, pred)
        coefs = np.round(pipe.named_steps["regressor"].coef_, 3)
        print(f"alpha={alpha:<6} | MSE: {mse:7.4f} | R2: {r2:.4f} | coefs={coefs}")

    # 3. Hyperparameter tuning with GridSearchCV + Pipeline
    pipeline = Pipeline([("scaler", StandardScaler()), ("regressor", Ridge())])
    params = {"regressor__alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]}
    grid = GridSearchCV(
        pipeline,
        param_grid=params,
        cv=5,
        scoring="neg_mean_squared_error",
    )
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    best_pred = best_model.predict(X_test)
    print("\n--- GridSearchCV Best Ridge Model ---")
    print("Best Params:", grid.best_params_)
    print(f"Best CV RMSE: {np.sqrt(-grid.best_score_):.4f}")
    print(f"Test MSE: {mean_squared_error(y_test, best_pred):.4f}")
    print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, best_pred)):.4f}")
    print(f"Test R2: {r2_score(y_test, best_pred):.4f}")


if __name__ == "__main__":
    main()
