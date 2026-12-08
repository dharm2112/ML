"""Scikit-learn Elastic Net: GridSearchCV over (alpha, l1_ratio) and 4-Model Comparison."""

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

    feature_cols = [c for c in train_df.columns if c != "price"]
    X_train, y_train = train_df[feature_cols], train_df["price"]
    X_test, y_test = test_df[feature_cols], test_df["price"]

    # 1. Tune ElasticNet (alpha + l1_ratio) with GridSearchCV + Pipeline
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", ElasticNet(max_iter=10000)),
    ])
    params = {
        "regressor__alpha": [0.001, 0.01, 0.1, 1.0, 10.0],
        "regressor__l1_ratio": [0.2, 0.5, 0.8, 0.95],
    }
    grid = GridSearchCV(
        pipeline,
        param_grid=params,
        cv=5,
        scoring="neg_mean_squared_error",
    )
    grid.fit(X_train, y_train)
    best_en = grid.best_estimator_

    print("--- GridSearchCV Best ElasticNet ---")
    print("Best Params:", grid.best_params_)
    print(f"Best CV RMSE: {np.sqrt(-grid.best_score_):.4f}")

    # 2. Compare Linear, Ridge, Lasso, ElasticNet side-by-side
    models = {
        "LinearRegression": Pipeline([("scaler", StandardScaler()), ("regressor", LinearRegression())]),
        "Ridge(alpha=0.1)": Pipeline([("scaler", StandardScaler()), ("regressor", Ridge(alpha=0.1))]),
        "Lasso(alpha=0.1)": Pipeline([("scaler", StandardScaler()), ("regressor", Lasso(alpha=0.1, max_iter=10000))]),
        "ElasticNet(best)": best_en,
    }

    print("\n--- 4-Model Comparison on Test Set ---")
    for name, pipe in models.items():
        if name != "ElasticNet(best)":
            pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, pred)
        coefs = np.round(pipe.named_steps["regressor"].coef_, 3)
        print(f"{name:<18} | MSE: {mse:6.4f} | RMSE: {rmse:6.4f} | R2: {r2:.4f} | coefs={coefs}")


if __name__ == "__main__":
    main()
