"""From-scratch Simple Linear Regression using Gradient Descent."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


class LinearRegression:
    """Simple Linear Regression implemented using Gradient Descent.

    Fits a linear model ``y_hat = intercept + slope * x`` by minimizing
    Mean Squared Error (MSE) iteratively.
    """

    def __init__(self, learning_rate: float = 0.01, epochs: int = 1000) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if epochs <= 0:
            raise ValueError("epochs must be a positive integer.")

        self.learning_rate = learning_rate
        self.epochs = epochs
        self.slope: float = 0.0
        self.intercept: float = 0.0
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

    def fit(self, X: ArrayLike, y: ArrayLike) -> "LinearRegression":
        """Train the model using batch Gradient Descent.

        Parameters
        ----------
        X : ArrayLike
            1D input feature values of shape (n_samples,).
        y : ArrayLike
            1D target values of shape (n_samples,).

        Returns
        -------
        LinearRegression
            The fitted estimator instance.
        """
        X_arr = self._to_1d_float_array(X, "X")
        y_arr = self._to_1d_float_array(y, "y")

        if len(X_arr) != len(y_arr):
            raise ValueError("X and y must have equal, non-zero lengths.")

        n = len(X_arr)
        self.slope = 0.0
        self.intercept = 0.0
        self.loss_history_ = []

        for _ in range(self.epochs):
            predictions = self.slope * X_arr + self.intercept
            errors = y_arr - predictions
            mse = float(np.mean(errors ** 2))
            self.loss_history_.append(mse)

            # Partial derivatives of MSE with respect to slope and intercept
            slope_gradient = (-2.0 / n) * float(np.sum(X_arr * errors))
            intercept_gradient = (-2.0 / n) * float(np.sum(errors))

            self.slope -= self.learning_rate * slope_gradient
            self.intercept -= self.learning_rate * intercept_gradient

        self._is_fitted = True
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Predict target values for new input data.

        Parameters
        ----------
        X : ArrayLike
            1D input feature values.

        Returns
        -------
        NDArray[np.float64]
            Predicted values.
        """
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before calling predict.")

        X_arr = self._to_1d_float_array(X, "X")
        return self.slope * X_arr + self.intercept


if __name__ == "__main__":
    X_train = np.array([1, 2, 3, 4, 5, 6, 7], dtype=float)
    y_train = np.array([30, 40, 50, 60, 70, 80, 90], dtype=float)

    model = LinearRegression(learning_rate=0.01, epochs=10000)
    model.fit(X_train, y_train)

    sample_inputs = [2.5, 5.5, 8.0]
    predictions = model.predict(sample_inputs)

    print(f"Slope: {model.slope:.6f}")
    print(f"Intercept: {model.intercept:.6f}")
    print(f"Final Training MSE: {model.loss_history_[-1]:.8f}")
    print("Sample Predictions:")
    for hours, pred in zip(sample_inputs, predictions):
        print(f"  study_hours={hours} -> predicted_exam_score={pred:.4f}")
