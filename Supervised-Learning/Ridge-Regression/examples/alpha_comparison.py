"""Compare how Ridge coefficients shrink as alpha increases."""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

rng = np.random.default_rng(42)
X = np.linspace(-3, 3, 40).reshape(-1, 1)
y = 2.0 + 1.5 * X.ravel() - 0.8 * (X.ravel() ** 2) + rng.normal(0, 0.8, size=40)

for alpha in [0.01, 1.0, 10.0, 100.0]:
    model = Pipeline([
        ("poly", PolynomialFeatures(degree=5, include_bias=False)),
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=alpha)),
    ])
    model.fit(X, y)
    coefs = np.round(model.named_steps["ridge"].coef_, 3)
    print(f"alpha={alpha:<6} | poly degree-5 coefs = {coefs}")
