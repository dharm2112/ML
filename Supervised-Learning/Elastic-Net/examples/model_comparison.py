"""Practical Assignment: Compare Linear, Ridge, Lasso, and Elastic Net on House Prices."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    module_dir = Path(__file__).resolve().parents[1]
    train_df = pd.read_csv(module_dir / "datasets" / "train.csv")
    test_df = pd.read_csv(module_dir / "datasets" / "test.csv")

    print("Missing values (train):", int(train_df.isnull().sum().sum()))
    print("Duplicate rows (train):", int(train_df.duplicated().sum()))

    feature_cols = [c for c in train_df.columns if c != "price"]
    X_train, y_train = train_df[feature_cols], train_df["price"]
    X_test, y_test = test_df[feature_cols], test_df["price"]

    # Baseline Linear Regression
    lin_pipe = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
    lin_pipe.fit(X_train, y_train)

    # Tuned Ridge
    ridge_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Ridge())]),
        {"reg__alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]},
        cv=5,
        scoring="neg_mean_squared_error",
    ).fit(X_train, y_train)

    # Tuned Lasso
    lasso_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Lasso(max_iter=10000))]),
        {"reg__alpha": [0.001, 0.01, 0.1, 1.0, 5.0]},
        cv=5,
        scoring="neg_mean_squared_error",
    ).fit(X_train, y_train)

    # Tuned Elastic Net
    en_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", ElasticNet(max_iter=10000))]),
        {"reg__alpha": [0.001, 0.01, 0.1, 1.0], "reg__l1_ratio": [0.2, 0.5, 0.8]},
        cv=5,
        scoring="neg_mean_squared_error",
    ).fit(X_train, y_train)

    fitted = {
        "LinearRegression": lin_pipe,
        "Ridge": ridge_grid.best_estimator_,
        "Lasso": lasso_grid.best_estimator_,
        "ElasticNet": en_grid.best_estimator_,
    }

    rows = []
    for name, est in fitted.items():
        preds = est.predict(X_test)
        mse = mean_squared_error(y_test, preds)
        rows.append({
            "Model": name,
            "MSE": round(mse, 4),
            "RMSE": round(float(np.sqrt(mse)), 4),
            "R2": round(r2_score(y_test, preds), 4),
        })
    print("\n=== Test Metrics ===")
    print(pd.DataFrame(rows).to_string(index=False))

    coef_table = pd.DataFrame(
        {name: est.named_steps["reg"].coef_ for name, est in fitted.items()},
        index=feature_cols,
    ).round(4)
    print("\n=== Standardized Coefficients ===")
    print(coef_table.to_string())


if __name__ == "__main__":
    main()
