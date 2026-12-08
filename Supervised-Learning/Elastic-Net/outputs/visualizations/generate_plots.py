"""Generate Elastic Net & 4-Model Regularization Comparison visualizations."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    vis_dir = Path(__file__).resolve().parent
    module_dir = vis_dir.parents[1]
    train_df = pd.read_csv(module_dir / "datasets" / "train.csv")

    feature_cols = [c for c in train_df.columns if c != "price"]
    X_train = train_df[feature_cols]
    y_train = train_df["price"]

    # Plot 1: Coefficient comparison across Linear, Ridge, Lasso, ElasticNet
    models = {
        "Linear": Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]),
        "Ridge (a=1.0)": Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=1.0))]),
        "Lasso (a=0.1)": Pipeline([("scaler", StandardScaler()), ("reg", Lasso(alpha=0.1, max_iter=10000))]),
        "ElasticNet (a=0.1, r=0.5)": Pipeline([("scaler", StandardScaler()), ("reg", ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000))]),
    }

    coef_matrix = {}
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        coef_matrix[name] = pipe.named_steps["reg"].coef_

    x = np.arange(len(feature_cols))
    width = 0.2
    plt.figure(figsize=(10, 5))
    for idx, (name, coefs) in enumerate(coef_matrix.items()):
        plt.bar(x + idx * width, coefs, width=width, label=name)
    plt.xticks(x + 1.5 * width, feature_cols, rotation=20)
    plt.axhline(0, color="black", linestyle="--", linewidth=0.8)
    plt.ylabel("Standardized Coefficient")
    plt.title("Regularization Comparison: Linear vs. Ridge vs. Lasso vs. Elastic Net")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(vis_dir / "regularization_comparison.png", dpi=150)
    plt.close()

    # Plot 2: Elastic Net coefficient path vs alpha (l1_ratio=0.5)
    alphas = np.logspace(-3, 1.5, 40)
    coefs = []
    for alpha in alphas:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("reg", ElasticNet(alpha=alpha, l1_ratio=0.5, max_iter=10000)),
        ])
        pipe.fit(X_train, y_train)
        coefs.append(pipe.named_steps["reg"].coef_)
    coefs_arr = np.array(coefs)

    plt.figure(figsize=(9, 5))
    for i, col in enumerate(feature_cols):
        plt.plot(alphas, coefs_arr[:, i], label=col, linewidth=2)
    plt.xscale("log")
    plt.axhline(0, color="black", linestyle="--", linewidth=0.8)
    plt.xlabel("Alpha (log scale)")
    plt.ylabel("Standardized Coefficient")
    plt.title("Elastic Net (l1_ratio=0.5): Coefficient Path vs. Alpha")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(vis_dir / "elastic_net_coefficient_path.png", dpi=150)
    plt.close()

    print("Saved Elastic Net visualizations to", vis_dir)


if __name__ == "__main__":
    main()
