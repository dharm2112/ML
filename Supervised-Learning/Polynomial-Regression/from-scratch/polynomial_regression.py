"""From-scratch Polynomial Regression using NumPy (Normal Equation & Gradient Descent)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


class PolynomialRegression:
    """Single-feature Polynomial Regression implemented from scratch with NumPy.

    Transforms 1D input ``x`` into ``[x, x^2, ..., x^degree]``, optionally
    standardizes the expanded features for numerical stability, and fits a
    linear model using either the closed-form (Ridge-stabilized) Normal Equation
    or batch Gradient Descent.
    """

    def __init__(
        self,
        degree: int = 2,
        learning_rate: float = 0.05,
        epochs: int = 5000,
        method: Literal["closed_form", "gradient_descent"] = "closed_form",
        alpha: float = 0.0,
        scale_features: bool = True,
    ) -> None:
        if not isinstance(degree, int) or isinstance(degree, bool) or degree < 1:
            raise ValueError("degree must be an integer >= 1.")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if epochs <= 0:
            raise ValueError("epochs must be a positive integer.")
        if method not in ("closed_form", "gradient_descent"):
            raise ValueError("method must be 'closed_form' or 'gradient_descent'.")
        if alpha < 0:
            raise ValueError("alpha must be non-negative.")

        self.degree = degree
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.method = method
        self.alpha = alpha
        self.scale_features = scale_features

        self.weights_: NDArray[np.float64] = np.empty(0, dtype=float)
        self.intercept_: float = 0.0
        self.feature_mean_: NDArray[np.float64] = np.empty(0, dtype=float)
        self.feature_std_: NDArray[np.float64] = np.empty(0, dtype=float)
        self.loss_history_: list[float] = []
        self._is_fitted: bool = False

    @staticmethod
    def _to_1d_float_array(values: ArrayLike, name: str) -> NDArray[np.float64]:
        """Convert input to a validated 1D finite float array."""
        arr = np.asarray(values, dtype=float)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr.reshape(-1)
        elif arr.ndim != 1:
            raise ValueError(
                f"{name} must be 1D or a single-column 2D array, got shape {arr.shape}."
            )

        if len(arr) == 0:
            raise ValueError(f"{name} must not be empty.")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must contain only finite values.")
        return arr

    def _expand_features(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Generate polynomial feature matrix [x^1, x^2, ..., x^degree]."""
        return np.column_stack([x ** d for d in range(1, self.degree + 1)])

    def _standardize(
        self, X_poly: NDArray[np.float64], fit: bool
    ) -> NDArray[np.float64]:
        """Standardize polynomial features using training mean and std."""
        if not self.scale_features:
            return X_poly

        if fit:
            self.feature_mean_ = np.mean(X_poly, axis=0)
            std = np.std(X_poly, axis=0)
            # Avoid division by zero for constant columns
            self.feature_std_ = np.where(std == 0.0, 1.0, std)

        return (X_poly - self.feature_mean_) / self.feature_std_

    def fit(self, X: ArrayLike, y: ArrayLike) -> "PolynomialRegression":
        """Fit the polynomial regression model."""
        x_arr = self._to_1d_float_array(X, "X")
        y_arr = self._to_1d_float_array(y, "y")

        if len(x_arr) != len(y_arr):
            raise ValueError("X and y must have equal, non-zero lengths.")

        X_poly = self._expand_features(x_arr)
        Z = self._standardize(X_poly, fit=True)
        n_samples, n_features = Z.shape
        self.loss_history_ = []

        if self.method == "closed_form":
            # Augment with bias column; do not regularize the intercept
            design = np.column_stack([np.ones(n_samples, dtype=float), Z])
            reg_matrix = self.alpha * np.eye(n_features + 1, dtype=float)
            reg_matrix[0, 0] = 0.0
            lhs = design.T @ design + reg_matrix
            rhs = design.T @ y_arr
            theta = np.linalg.solve(lhs, rhs)
            self.intercept_ = float(theta[0])
            self.weights_ = theta[1:].astype(float)
            preds = design @ theta
            self.loss_history_.append(float(np.mean((y_arr - preds) ** 2)))
        else:
            self.weights_ = np.zeros(n_features, dtype=float)
            self.intercept_ = 0.0
            for _ in range(self.epochs):
                preds = Z @ self.weights_ + self.intercept_
                errors = preds - y_arr
                mse = float(np.mean(errors ** 2))
                self.loss_history_.append(mse)

                grad_w = (2.0 / n_samples) * (Z.T @ errors) + (
                    2.0 * self.alpha / n_samples
                ) * self.weights_
                grad_b = (2.0 / n_samples) * float(np.sum(errors))

                self.weights_ -= self.learning_rate * grad_w
                self.intercept_ -= self.learning_rate * grad_b

        self._is_fitted = True
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Predict target values for new input data."""
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before calling predict().")

        x_arr = self._to_1d_float_array(X, "X")
        X_poly = self._expand_features(x_arr)
        Z = self._standardize(X_poly, fit=False)
        return Z @ self.weights_ + self.intercept_

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Compute R-squared (coefficient of determination) on (X, y)."""
        y_arr = self._to_1d_float_array(y, "y")
        preds = self.predict(X)
        if len(preds) != len(y_arr):
            raise ValueError("X and y must have equal lengths.")
        ss_res = float(np.sum((y_arr - preds) ** 2))
        ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        if ss_tot == 0.0:
            return 1.0 if ss_res == 0.0 else 0.0
        return 1.0 - (ss_res / ss_tot)


def main() -> None:
    """Demonstrate from-scratch Polynomial Regression on the salary dataset."""
    data_dir = Path(__file__).resolve().parents[1] / "datasets"
    train_data = np.genfromtxt(data_dir / "train.csv", delimiter=",", names=True)
    test_data = np.genfromtxt(data_dir / "test.csv", delimiter=",", names=True)

    X_train, y_train = train_data["experience_years"], train_data["salary"]
    X_test, y_test = test_data["experience_years"], test_data["salary"]

    for method in ("closed_form", "gradient_descent"):
        model = PolynomialRegression(
            degree=2,
            method=method,
            learning_rate=0.1,
            epochs=8000,
            scale_features=True,
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mse = float(np.mean((y_test - preds) ** 2))
        r2 = model.score(X_test, y_test)
        print(f"Method: {method}")
        print(f"  Test MSE: {mse:.2f}")
        print(f"  Test R2:  {r2:.6f}")


if __name__ == "__main__":
    main()
