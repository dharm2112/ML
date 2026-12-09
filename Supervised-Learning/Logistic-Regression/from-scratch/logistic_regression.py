"""From-scratch Binary Logistic Regression using pure NumPy and Gradient Descent."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    """Compute the numerically stable sigmoid function 1 / (1 + exp(-z))."""
    z_clipped = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def compute_odds(prob: np.ndarray | float) -> np.ndarray | float:
    """Convert probability p in (0, 1) to odds p / (1 - p)."""
    p = np.clip(prob, 1e-15, 1.0 - 1e-15)
    return p / (1.0 - p)


def compute_log_odds(prob: np.ndarray | float) -> np.ndarray | float:
    """Convert probability p in (0, 1) to log odds (logit) log(p / (1 - p))."""
    return np.log(compute_odds(prob))


def binary_cross_entropy(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute mean Binary Cross-Entropy (Log Loss)."""
    p = np.clip(y_prob, 1e-15, 1.0 - 1e-15)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


class LogisticRegressionScratch:
    """Binary Logistic Regression trained via batch Gradient Descent.

    Parameters
    ----------
    learning_rate : float, default=0.1
        Step size for gradient descent updates.
    n_iters : int, default=2000
        Number of gradient descent iterations.
    reg_lambda : float, default=0.0
        L2 regularization strength (0.0 disables regularization).
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        n_iters: int = 2000,
        reg_lambda: float = 0.0,
    ) -> None:
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.reg_lambda = reg_lambda
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.loss_history: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticRegressionScratch:
        """Fit model weights and bias by minimizing Binary Cross-Entropy."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X_arr.shape

        self.weights = np.zeros(n_features, dtype=np.float64)
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.n_iters):
            linear_score = X_arr @ self.weights + self.bias
            y_prob = sigmoid(linear_score)

            error = y_prob - y_arr
            dw = (X_arr.T @ error) / n_samples
            if self.reg_lambda > 0.0:
                dw += (self.reg_lambda / n_samples) * self.weights
            db = float(np.mean(error))

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            loss = binary_cross_entropy(y_arr, y_prob)
            if self.reg_lambda > 0.0:
                loss += (self.reg_lambda / (2.0 * n_samples)) * float(
                    np.sum(self.weights**2)
                )
            self.loss_history.append(loss)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return predicted probabilities of shape (n_samples, 2) for [class 0, class 1]."""
        if self.weights is None:
            raise RuntimeError("Model must be fitted before calling predict_proba.")
        X_arr = np.asarray(X, dtype=np.float64)
        p1 = sigmoid(X_arr @ self.weights + self.bias)
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary class labels using the given probability threshold."""
        p1 = self.predict_proba(X)[:, 1]
        return (p1 >= threshold).astype(int)

    def score(self, X: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> float:
        """Return classification accuracy on (X, y)."""
        y_pred = self.predict(X, threshold=threshold)
        return float(np.mean(y_pred == np.asarray(y, dtype=int)))


def _standardize(
    X_train: np.ndarray, X_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Standardize features using training mean and std (leak-free)."""
    mean = X_train.mean(axis=0)
    std = np.where(X_train.std(axis=0) == 0.0, 1.0, X_train.std(axis=0))
    return (X_train - mean) / std, (X_test - mean) / std


def main() -> None:
    """Demonstrate manual sigmoid, odds/log-odds, and from-scratch training."""
    print("=== 1. Manual Sigmoid Examples ===")
    for z in [-5, -2, 0, 2, 5]:
        print(f"z = {z:>2} -> sigmoid(z) = {sigmoid(z):.4f}")

    print("\n=== 2. Probability, Odds, and Log Odds ===")
    for p in [0.1, 0.25, 0.5, 0.8, 0.9]:
        print(
            f"p = {p:.2f} -> odds = {compute_odds(p):>6.4f} -> "
            f"log_odds = {compute_log_odds(p):>7.4f}"
        )

    module_dir = Path(__file__).resolve().parents[1]
    train_df = pd.read_csv(module_dir / "datasets" / "train.csv")
    test_df = pd.read_csv(module_dir / "datasets" / "test.csv")

    feature_cols = [c for c in train_df.columns if c != "passed"]
    X_train_raw = train_df[feature_cols].to_numpy()
    y_train = train_df["passed"].to_numpy()
    X_test_raw = test_df[feature_cols].to_numpy()
    y_test = test_df["passed"].to_numpy()

    X_train, X_test = _standardize(X_train_raw, X_test_raw)

    model = LogisticRegressionScratch(learning_rate=0.1, n_iters=2000, reg_lambda=0.1)
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    test_acc = model.score(X_test, y_test)
    test_loss = binary_cross_entropy(y_test, y_prob)

    print("\n=== 3. From-Scratch Logistic Regression (Student Pass Dataset) ===")
    print(f"Initial Loss : {model.loss_history[0]:.4f}")
    print(f"Final Loss   : {model.loss_history[-1]:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Log Loss: {test_loss:.4f}")
    print(f"Intercept b0 : {model.bias:.4f}")
    for name, w in zip(feature_cols, model.weights):
        print(f"  {name:<22}: weight = {w:>7.4f}, odds_ratio = {np.exp(w):.4f}")


if __name__ == "__main__":
    main()
