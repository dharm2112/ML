"""Ridge Regression (L2 Regularization) implemented from scratch using NumPy."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd


class RidgeRegressionFromScratch:
    """Ridge Regression supporting closed-form Normal Equation and Batch Gradient Descent.

    Both solvers standardize features (when ``scale_features=True``) and leave the
    intercept unpenalized, matching standard statistical and Scikit-learn conventions.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        method: Literal["closed_form", "gradient_descent"] = "closed_form",
        learning_rate: float = 0.05,
        epochs: int = 2000,
        scale_features: bool = True,
    ) -> None:
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha}.")
        if method not in ("closed_form", "gradient_descent"):
            raise ValueError(
                f"method must be 'closed_form' or 'gradient_descent', got {method!r}."
            )
        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {learning_rate}.")
        if epochs <= 0:
            raise ValueError(f"epochs must be > 0, got {epochs}.")

        self.alpha = float(alpha)
        self.method = method
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.scale_features = bool(scale_features)

        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.loss_history_: list[float] = []

    @staticmethod
    def _validate_inputs(
        X: np.ndarray | list[list[float]],
        y: np.ndarray | list[float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")
        if not np.all(np.isfinite(X_arr)):
            raise ValueError("X must contain only finite numeric values.")

        if y is None:
            return X_arr, None

        y_arr = np.asarray(y, dtype=float).ravel()
        if y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError(
                f"X and y must have equal length, got {X_arr.shape[0]} and {y_arr.shape[0]}."
            )
        if not np.all(np.isfinite(y_arr)):
            raise ValueError("y must contain only finite numeric values.")
        return X_arr, y_arr

    def _standardize_fit(self, X: np.ndarray) -> np.ndarray:
        if not self.scale_features:
            self.mean_ = np.zeros(X.shape[1], dtype=float)
            self.scale_ = np.ones(X.shape[1], dtype=float)
            return X
        self.mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        self.scale_ = np.where(std == 0.0, 1.0, std)
        return (X - self.mean_) / self.scale_

    def _standardize_transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.scale_ is not None
        return (X - self.mean_) / self.scale_

    def fit(self, X: np.ndarray | list[list[float]], y: np.ndarray | list[float]) -> RidgeRegressionFromScratch:
        """Fit Ridge Regression weights on training features X and target y."""
        X_arr, y_arr = self._validate_inputs(X, y)
        assert y_arr is not None

        n_samples, n_features = X_arr.shape
        X_scaled = self._standardize_fit(X_arr)
        self.loss_history_ = []

        if self.method == "closed_form":
            X_design = np.column_stack([np.ones(n_samples), X_scaled])
            penalty_matrix = np.eye(n_features + 1, dtype=float)
            penalty_matrix[0, 0] = 0.0  # Do not penalize the intercept.
            # Scale alpha by n_samples when using MSE objective: MSE + alpha * ||w||^2
            lhs = (X_design.T @ X_design) / n_samples + self.alpha * penalty_matrix
            rhs = (X_design.T @ y_arr) / n_samples
            theta = np.linalg.solve(lhs, rhs)
            self.intercept_ = float(theta[0])
            self.coef_ = theta[1:].copy()
        else:
            weights = np.zeros(n_features, dtype=float)
            bias = 0.0
            for _ in range(self.epochs):
                y_pred = X_scaled @ weights + bias
                error = y_pred - y_arr
                loss = float(np.mean(error ** 2) + self.alpha * np.sum(weights ** 2))
                self.loss_history_.append(loss)

                grad_w = (2.0 / n_samples) * (X_scaled.T @ error) + 2.0 * self.alpha * weights
                grad_b = (2.0 / n_samples) * float(np.sum(error))

                weights -= self.learning_rate * grad_w
                bias -= self.learning_rate * grad_b

            self.coef_ = weights
            self.intercept_ = float(bias)

        return self

    def predict(self, X: np.ndarray | list[list[float]]) -> np.ndarray:
        """Predict target values for input features X."""
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        X_arr, _ = self._validate_inputs(X)
        X_scaled = self._standardize_transform(X_arr)
        return X_scaled @ self.coef_ + self.intercept_

    def score(self, X: np.ndarray | list[list[float]], y: np.ndarray | list[float]) -> float:
        """Compute R-squared (coefficient of determination) on (X, y)."""
        _, y_arr = self._validate_inputs(X, y)
        assert y_arr is not None
        y_pred = self.predict(X)
        ss_res = float(np.sum((y_arr - y_pred) ** 2))
        ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        if ss_tot == 0.0:
            return 1.0 if ss_res == 0.0 else 0.0
        return 1.0 - ss_res / ss_tot


def main() -> None:
    module_dir = Path(__file__).resolve().parents[1]
    train_df = pd.read_csv(module_dir / "datasets" / "train.csv")
    test_df = pd.read_csv(module_dir / "datasets" / "test.csv")

    feature_cols = [c for c in train_df.columns if c != "price"]
    X_train, y_train = train_df[feature_cols].to_numpy(), train_df["price"].to_numpy()
    X_test, y_test = test_df[feature_cols].to_numpy(), test_df["price"].to_numpy()

    for method in ("closed_form", "gradient_descent"):
        model = RidgeRegressionFromScratch(alpha=0.1, method=method, learning_rate=0.05, epochs=3000)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mse = float(np.mean((y_test - preds) ** 2))
        r2 = model.score(X_test, y_test)
        print(f"[{method}] Test MSE: {mse:.4f} | Test R2: {r2:.4f}")
        print(f"  Intercept: {model.intercept_:.4f}")
        print("  Coefficients:", dict(zip(feature_cols, np.round(model.coef_, 4))))


if __name__ == "__main__":
    main()
