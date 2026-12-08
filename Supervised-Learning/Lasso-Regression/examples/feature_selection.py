"""Demonstrate automatic feature selection with Lasso on noisy features."""

import numpy as np
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
n = 120
x_useful_1 = rng.normal(size=n)
x_useful_2 = rng.normal(size=n)
x_noise_1 = rng.normal(size=n)
x_noise_2 = rng.normal(size=n)
x_noise_3 = rng.normal(size=n)

X = np.column_stack([x_useful_1, x_useful_2, x_noise_1, x_noise_2, x_noise_3])
y = 3.0 + 4.5 * x_useful_1 - 2.5 * x_useful_2 + rng.normal(0, 0.5, size=n)

feature_names = ["useful_1", "useful_2", "noise_1", "noise_2", "noise_3"]
model = Pipeline([
    ("scaler", StandardScaler()),
    ("lasso", Lasso(alpha=0.2)),
])
model.fit(X, y)

for name, coef in zip(feature_names, model.named_steps["lasso"].coef_):
    status = "DROPPED (0.0)" if abs(coef) < 1e-8 else f"{coef:+.4f}"
    print(f"{name:<10}: {status}")
