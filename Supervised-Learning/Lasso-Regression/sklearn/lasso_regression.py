"""Scikit-learn Lasso Regression: OLS vs. Lasso, Feature Selection, and GridSearchCV."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression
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

    # 1. Baseline OLS
    ols_pipe = Pipeline([("scaler", StandardScaler()), ("regressor", LinearRegression())])
    ols_pipe.fit(X_train, y_train)
    ols_pred = ols_pipe.predict(X_test)
    print(
        f"OLS Baseline | MSE: {mean_squared_error(y_test, ols_pred):.4f} "
        f"| R2: {r2_score(y_test, ols_pred):.4f}"
    )

    # 2. Alpha sweep with Lasso
    print("\n--- Lasso Alpha Sweep ---")
    for alpha in [0.01, 0.1, 1.0, 5.0, 10.0]:
        pipe = Pipeline([("scaler", StandardScaler()), ("regressor", Lasso(alpha=alpha, max_iter=10000))])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        r2 = r2_score(y_test, pred)
        coefs = pipe.named_steps["regressor"].coef_
        zeroed = [f for f, w in zip(feature_cols, coefs) if abs(w) < 1e-8]
        print(
            f"alpha={alpha:<5} | MSE: {mse:7.4f} | R2: {r2:.4f} "
            f"| coefs={np.round(coefs, 3)} | zeroed={zeroed}"
        )

    # 3. Hyperparameter tuning with GridSearchCV + Pipeline
    pipeline = Pipeline([("scaler", StandardScaler()), ("regressor", Lasso(max_iter=10000))])
    params = {"regressor__alpha": [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0]}
    grid = GridSearchCV(
        pipeline,
        param_grid=params,
        cv=5,
        scoring="neg_mean_squared_error",
    )
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    best_pred = best_model.predict(X_test)
    best_coefs = best_model.named_steps["regressor"].coef_
    print("\n--- GridSearchCV Best Lasso Model ---")
    print("Best Params:", grid.best_params_)
    print(f"Best CV RMSE: {np.sqrt(-grid.best_score_):.4f}")
    print(f"Test MSE: {mean_squared_error(y_test, best_pred):.4f}")
    print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, best_pred)):.4f}")
    print(f"Test R2: {r2_score(y_test, best_pred):.4f}")
    print("Selected Features:", dict(zip(feature_cols, np.round(best_coefs, 4))))


if __name__ == "__main__":
    main()
