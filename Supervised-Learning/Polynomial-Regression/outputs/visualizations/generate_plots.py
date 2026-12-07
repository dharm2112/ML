"""Generate educational visualizations for Polynomial Regression."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

OUTPUT_DIR = Path(__file__).resolve().parent
MODULE_DIR = OUTPUT_DIR.parents[1]
DATA_DIR = MODULE_DIR / "datasets"


def _fit_poly(X: pd.DataFrame, y: pd.Series, degree: int) -> Pipeline:
    pipe = Pipeline(
        [
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("scaler", StandardScaler()),
            ("lr", LinearRegression()),
        ]
    )
    pipe.fit(X, y)
    return pipe


def plot_linear_vs_polynomial(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Plot Linear (degree 1) vs Quadratic (degree 2) fit on Salary data."""
    x_grid = pd.DataFrame(
        {"experience_years": np.linspace(0.5, 10.0, 200)}
    )
    deg1 = _fit_poly(X_train, y_train, degree=1)
    deg2 = _fit_poly(X_train, y_train, degree=2)

    plt.figure(figsize=(8, 5))
    plt.scatter(X_train["experience_years"], y_train, color="tab:blue", label="Train Data")
    plt.scatter(X_test["experience_years"], y_test, color="tab:green", marker="^", s=70, label="Test Data")
    plt.plot(x_grid["experience_years"], deg1.predict(x_grid), color="tab:red", linestyle="--", label="Linear (Degree 1)")
    plt.plot(x_grid["experience_years"], deg2.predict(x_grid), color="tab:orange", linewidth=2.2, label="Polynomial (Degree 2)")
    plt.title("Linear Regression vs Polynomial Regression (Salary Prediction)")
    plt.xlabel("Experience (Years)")
    plt.ylabel("Salary")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "linear_vs_polynomial.png", dpi=150)
    plt.close()


def plot_degree_comparison(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Plot degrees 1, 2, 3, and 10 to illustrate underfitting vs overfitting."""
    x_grid = pd.DataFrame({"experience_years": np.linspace(0.5, 10.0, 300)})
    degrees = [1, 2, 3, 10]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, degree in zip(axes.flat, degrees):
        model = _fit_poly(X_train, y_train, degree=degree)
        test_mse = mean_squared_error(y_test, model.predict(X_test))

        ax.scatter(X_train["experience_years"], y_train, color="tab:blue", s=30, label="Train")
        ax.scatter(X_test["experience_years"], y_test, color="tab:green", marker="^", s=50, label="Test")
        ax.plot(x_grid["experience_years"], model.predict(x_grid), color="tab:red", linewidth=2)
        ax.set_title(f"Degree {degree} (Test MSE: {test_mse:,.0f})")
        ax.grid(alpha=0.3)
        ax.set_ylim(-20000, 460000)

    axes[0, 0].legend(loc="upper left")
    fig.suptitle("Effect of Polynomial Degree: Underfitting vs. Overfitting", fontsize=13)
    fig.supxlabel("Experience (Years)")
    fig.supylabel("Salary")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "degree_comparison_overfitting.png", dpi=150)
    plt.close()


def plot_train_vs_test_error(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Plot Train vs Test RMSE across polynomial degrees 1..10."""
    degrees = list(range(1, 11))
    train_rmse, test_rmse = [], []

    for degree in degrees:
        model = _fit_poly(X_train, y_train, degree=degree)
        train_rmse.append(float(np.sqrt(mean_squared_error(y_train, model.predict(X_train)))))
        test_rmse.append(float(np.sqrt(mean_squared_error(y_test, model.predict(X_test)))))

    plt.figure(figsize=(8, 5))
    plt.plot(degrees, train_rmse, marker="o", label="Train RMSE")
    plt.plot(degrees, test_rmse, marker="s", label="Test RMSE")
    plt.yscale("log")
    plt.xticks(degrees)
    plt.title("Train vs. Test RMSE by Polynomial Degree (Log Scale)")
    plt.xlabel("Polynomial Degree")
    plt.ylabel("RMSE (log scale)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "train_vs_test_error.png", dpi=150)
    plt.close()


def main() -> None:
    """Load data and generate all Polynomial Regression visualizations."""
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    X_train, y_train = train_df[["experience_years"]], train_df["salary"]
    X_test, y_test = test_df[["experience_years"]], test_df["salary"]

    plot_linear_vs_polynomial(X_train, y_train, X_test, y_test)
    plot_degree_comparison(X_train, y_train, X_test, y_test)
    plot_train_vs_test_error(X_train, y_train, X_test, y_test)
    print(f"Saved plots to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
