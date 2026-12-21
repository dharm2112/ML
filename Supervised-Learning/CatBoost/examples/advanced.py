"""Contrast a prefix encoder with native training, then try Python callbacks."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT / "production"), str(ROOT / "from-scratch")])
from churn import BASE, OUT, save
from ordered import TinyBoost


class Squared:
    def calc_ders_range(self, approxes, targets, weights):
        # CatBoost requests negative first and second derivatives.
        result = []
        for i in range(len(targets)):
            weight = 1. if weights is None else weights[i]
            result.append(((targets[i]-approxes[i])*weight, -weight))
        return result


class Absolute:
    def is_max_optimal(self):
        return False

    def evaluate(self, approxes, target, weight):
        error, total = 0., 0.
        for i in range(len(target)):
            w = 1. if weight is None else weight[i]
            error += w*abs(target[i]-approxes[0][i])
            total += w
        return error, total

    def get_final_error(self, error, weight):
        return error / max(weight, 1e-12)


def run():
    rng = np.random.default_rng(42)
    x = pd.DataFrame(dict(age=rng.integers(18, 26, 160),
                          city=rng.choice(["Ahmedabad", "Surat", "Vadodara", "Rajkot"], 160)))
    y = ((x.age + 3*(x.city == "Surat") + rng.normal(size=len(x))) > 22).astype(float)
    a, b = x.iloc[:120], x.iloc[120:]
    train, test = y.iloc[:120], y.iloc[120:]
    tiny = TinyBoost().fit(a.age, a.city, train)
    scores = {"tiny": mean_squared_error(test, tiny.predict(b.age, b.city))}
    for name, kwargs in [("ordered", dict(boosting_type="Ordered", one_hot_max_size=1)),
                         ("plain", dict(boosting_type="Plain", one_hot_max_size=1)),
                         ("one_hot", dict(boosting_type="Plain", one_hot_max_size=4)),
                         ("custom", dict(loss_function=Squared(), eval_metric=Absolute()))]:
        model = CatBoostRegressor(**BASE, **kwargs, depth=2, iterations=5, learning_rate=.3,
                                  cat_features=["city"], l2_leaf_reg=1)
        model.fit(a, train)
        scores[name] = mean_squared_error(test, model.predict(b))
    return scores


if __name__ == "__main__":
    save(OUT / "advanced.json", run())
