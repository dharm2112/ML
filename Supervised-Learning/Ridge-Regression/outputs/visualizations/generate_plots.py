"""Generate Ridge Regression visualizations (coefficient shrinkage & CV error curve)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    vis_dir = Path(__file__).resolve().parent
    module_dir = vis_dir.parents[1]
    train_df = pd.read_csv(module_dir / "datasets" / "train.csv")

    feature_cols = [c for c in train_df.columns if c != "price"]
    X_train = train_df[feature_cols]
    y_train = train_df["price"]

    alphas = np.logspace(-3, 3, 40)
    coefs = []
    cv_rmse = []

    for alpha in alphas:
        pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=alpha))])
        pipe.fit(X_train, y_train)
        coefs.append(pipe.named_steps["ridge"].coef_)
        neg_mse = cross_val_score(
            pipe, X_train, y_train, cv=5, scoring="neg_mean_squared_error"
        )
        cv_rmse.append(float(np.sqrt(-np.mean(neg_mse))))

    coefs_arr = np.array(coefs)

    # Plot 1: Ridge coefficient path
    plt.figure(figsize=(9, 5))
    for i, col in enumerate(feature_cols):
        plt.plot(alphas, coefs_arr[:, i], label=col, linewidth=2)
    plt.xscale("log")
    plt.axhline(0, color="black", linestyle="--", linewidth=0.8)
    plt.xlabel("Alpha (log scale)")
    plt.ylabel("Standardized Coefficient")
    plt.title("Ridge Regression: Coefficient Shrinkage vs. Alpha")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(vis_dir / "ridge_coefficient_path.png", dpi=150)
    plt.close()

    # Plot 2: 5-fold CV RMSE vs Alpha
    plt.figure(figsize=(8, 4.5))
    plt.plot(alphas, cv_rmse, marker="o", markersize=4, linewidth=2)
    plt.xscale("log")
    plt.xlabel("Alpha (log scale)")
    plt.ylabel("5-Fold CV RMSE")
    plt.title("Ridge Regression: Cross-Validation RMSE vs. Alpha")
    plt.tight_layout()
    plt.savefig(vis_dir / "ridge_cv_rmse.png", dpi=150)
    plt.close()

    print("Saved Ridge visualizations to", vis_dir)


if __name__ == "__main__":
    main()
