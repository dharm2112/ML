"""Scikit-learn Polynomial Regression: degree comparison and cross-validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "datasets"


def evaluate_degrees(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    degrees: tuple[int, ...] = (1, 2, 3, 4, 10),
) -> pd.DataFrame:
    """Train unregularized Polynomial Regression across degrees and compare metrics."""
    rows: list[dict[str, float | int]] = []
    for degree in degrees:
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        X_train_poly = poly.fit_transform(X_train)
        X_test_poly = poly.transform(X_test)

        model = LinearRegression()
        model.fit(X_train_poly, y_train)

        train_preds = model.predict(X_train_poly)
        test_preds = model.predict(X_test_poly)

        train_mse = float(mean_squared_error(y_train, train_preds))
        test_mse = float(mean_squared_error(y_test, test_preds))
        rows.append(
            {
                "degree": degree,
                "train_mse": train_mse,
                "test_mse": test_mse,
                "test_rmse": float(np.sqrt(test_mse)),
                "test_mae": float(mean_absolute_error(y_test, test_preds)),
                "test_r2": float(r2_score(y_test, test_preds)),
            }
        )
    return pd.DataFrame(rows)


def select_best_pipeline_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    degrees: tuple[int, ...] = (1, 2, 3, 4, 5),
    alpha: float = 0.01,
    cv: int = 5,
) -> tuple[int, Pipeline, list[tuple[int, float]]]:
    """Select polynomial degree using K-fold cross-validation on a Ridge Pipeline."""
    cv_results: list[tuple[int, float]] = []
    best_degree = degrees[0]
    best_rmse = float("inf")
    best_pipeline: Pipeline | None = None

    for degree in degrees:
        pipe = Pipeline(
            [
                ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=alpha)),
            ]
        )
        neg_mse_scores = cross_val_score(
            pipe, X_train, y_train, cv=cv, scoring="neg_mean_squared_error"
        )
        mean_rmse = float(np.sqrt(-np.mean(neg_mse_scores)))
        cv_results.append((degree, mean_rmse))
        if mean_rmse < best_rmse:
            best_rmse = mean_rmse
            best_degree = degree
            best_pipeline = pipe

    assert best_pipeline is not None
    best_pipeline.fit(X_train, y_train)
    return best_degree, best_pipeline, cv_results


def main() -> None:
    """Run degree comparison, cross-validation selection, and sample inference."""
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    sample_df = pd.read_csv(DATA_DIR / "sample_input.csv")

    X_train, y_train = train_df[["experience_years"]], train_df["salary"]
    X_test, y_test = test_df[["experience_years"]], test_df["salary"]

    print("=== Degree Comparison (Unregularized PolynomialFeatures + LinearRegression) ===")
    comparison = evaluate_degrees(X_train, y_train, X_test, y_test)
    print(comparison.to_string(index=False))

    print("\n=== Cross-Validation Degree Selection (Pipeline + StandardScaler + Ridge) ===")
    best_deg, best_pipe, cv_results = select_best_pipeline_cv(X_train, y_train)
    for deg, rmse in cv_results:
        print(f"  Degree {deg}: CV RMSE = {rmse:.2f}")
    print(f"Selected Best Degree: {best_deg}")

    test_preds = best_pipe.predict(X_test)
    print(
        f"Best Pipeline Test MSE={mean_squared_error(y_test, test_preds):.2f}, "
        f"R2={r2_score(y_test, test_preds):.6f}"
    )

    sample_preds = best_pipe.predict(sample_df[["experience_years"]])
    print("\nSample Input Predictions:")
    for exp, pred in zip(sample_df["experience_years"], sample_preds):
        print(f"  experience_years={exp} -> predicted_salary={pred:.2f}")


if __name__ == "__main__":
    main()
