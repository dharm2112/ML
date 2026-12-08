"""Elastic Net Regression (L1 + L2) from scratch using Coordinate Descent."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def soft_threshold(z: float, gamma: float) -> float:
    """Soft-thresholding operator: sign(z) * max(|z| - gamma, 0)."""
    if z > gamma:
        return z - gamma
    if z < -gamma:
        return z + gamma
    return 0.0


class ElasticNetFromScratch:
    """Elastic Net Regression solved via Coordinate Descent.

    Minimizes:
        (1 / (2 * n)) * ||y - Xw - b||^2
        + alpha * (l1_ratio * ||w||_1 + 0.5 * (1 - l1_ratio) * ||w||_2^2)
    matching Scikit-learn's ElasticNet objective convention.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        l1_ratio: float = 0.5,
        max_iter: int = 1000,
        tol: float = 1e-6,
        scale_features: bool = True,
    ) -> None:
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha}.")
        if not 0.0 <= l1_ratio <= 1.0:
            raise ValueError(f"l1_ratio must be in [0, 1], got {l1_ratio}.")
        if max_iter <= 0:
            raise ValueError(f"max_iter must be > 0, got {max_iter}.")
        if tol <= 0:
            raise ValueError(f"tol must be > 0, got {tol}.")

        self.alpha = float(alpha)
        self.l1_ratio = float(l1_ratio)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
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

    def fit(
        self, X: np.ndarray | list[list[float]], y: np.ndarray | list[float]
    ) -> ElasticNetFromScratch:
        """Fit Elastic Net weights using Coordinate Descent."""
        X_arr, y_arr = self._validate_inputs(X, y)
        assert y_arr is not None

        n_samples, n_features = X_arr.shape
        X_scaled = self._standardize_fit(X_arr)
        y_mean = float(np.mean(y_arr))
        y_centered = y_arr - y_mean

        l1_penalty = self.alpha * self.l1_ratio
        l2_penalty = self.alpha * (1.0 - self.l1_ratio)

        weights = np.zeros(n_features, dtype=float)
        col_norms = np.sum(X_scaled ** 2, axis=0) / n_samples
        self.loss_history_ = []

        for _ in range(self.max_iter):
            prev_weights = weights.copy()
            for j in range(n_features):
                denom = col_norms[j] + l2_penalty
                if denom == 0.0:
                    weights[j] = 0.0
                    continue
                residual_without_j = y_centered - X_scaled @ weights + weights[j] * X_scaled[:, j]
                rho_j = float((X_scaled[:, j] @ residual_without_j) / n_samples)
                weights[j] = soft_threshold(rho_j, l1_penalty) / denom

            residual = y_centered - X_scaled @ weights
            loss = float(
                0.5 * np.mean(residual ** 2)
                + l1_penalty * np.sum(np.abs(weights))
                + 0.5 * l2_penalty * np.sum(weights ** 2)
            )
            self.loss_history_.append(loss)

            if np.max(np.abs(weights - prev_weights)) < self.tol:
                break

        self.coef_ = weights
        self.intercept_ = y_mean - float(np.mean(X_scaled, axis=0) @ weights)
        return self

    def predict(self, X: np.ndarray | list[list[float]]) -> np.ndarray:
        """Predict target values for input features X."""
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        X_arr, _ = self._validate_inputs(X)
        X_scaled = self._standardize_transform(X_arr)
        return X_scaled @ self.coef_ + self.intercept_

    def score(self, X: np.ndarray | list[list[float]], y: np.ndarray | list[float]) -> float:
        """Compute R-squared on (X, y)."""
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

    for l1_ratio in (0.2, 0.5, 0.8):
        model = ElasticNetFromScratch(alpha=0.1, l1_ratio=l1_ratio)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mse = float(np.mean((y_test - preds) ** 2))
        r2 = model.score(X_test, y_test)
        print(f"l1_ratio={l1_ratio} | Test MSE: {mse:.4f} | Test R2: {r2:.4f}")
        print("  Coefficients:", dict(zip(feature_cols, np.round(model.coef_, 4))))


if __name__ == "__main__":
    main()
