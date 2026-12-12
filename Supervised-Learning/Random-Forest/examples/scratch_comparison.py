"""Compare teaching forests with sklearn, without promising identical RNG trees."""
from pathlib import Path
import sys
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_absolute_error

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "from-scratch"))
from random_forest import RandomForestClassifierScratch, RandomForestRegressorScratch


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    X = rng.normal(size=(70, 3))
    target = X[:, 0] * 3 + X[:, 1]
    a, b, c, d = train_test_split(X, (target > 0).astype(int), random_state=42, stratify=target > 0)
    for cls in [RandomForestClassifierScratch, RandomForestClassifier]:
        model = cls(n_estimators=15, max_depth=4, random_state=42).fit(a, c)
        print(cls.__name__, "accuracy:", accuracy_score(d, model.predict(b)))
    a, b, c, d = train_test_split(X, target, random_state=42)
    for cls in [RandomForestRegressorScratch, RandomForestRegressor]:
        model = cls(n_estimators=15, max_depth=4, random_state=42).fit(a, c)
        print(cls.__name__, "MAE:", mean_absolute_error(d, model.predict(b)))
