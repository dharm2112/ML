"""Minimal Polynomial Regression example matching the introductory notes."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures


def main() -> None:
    """Fit a degree-2 polynomial to y = x^2 + x + 1."""
    X = np.array([1, 2, 3, 4, 5, 6]).reshape(-1, 1)
    y = np.array([3, 7, 13, 21, 31, 43])

    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_poly = poly.fit_transform(X)
    print("Transformed features [x, x^2]:\n", X_poly)

    model = LinearRegression()
    model.fit(X_poly, y)

    y_pred = model.predict(X_poly)
    print("Predictions:", np.round(y_pred, 4))
    print(f"Intercept: {model.intercept_:.4f}, Coefficients: {np.round(model.coef_, 4)}")

    # Predict on unseen values using transform() ONLY (never fit_transform)
    X_new = np.array([[7], [8]])
    X_new_poly = poly.transform(X_new)
    print("Unseen predictions (x=7, 8):", np.round(model.predict(X_new_poly), 4))


if __name__ == "__main__":
    main()
