"""Small CPU exercises on synthetic regression data."""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from churn import OUT, save


def squared(pred, dataset):
    return pred - dataset.get_label(), np.ones_like(pred)


def mae(pred, dataset):
    return "absolute_error", np.abs(pred - dataset.get_label()).mean(), False


def run():
    x = np.random.default_rng(42).normal(size=(800, 3))
    y = 2*x[:, 0] + x[:, 1]*x[:, 2]
    params = dict(num_threads=1, seed=42, verbosity=-1, num_leaves=8, metric="None")
    results = {}
    for name, options in {
        "custom": dict(objective=squared),
        "goss": dict(data_sample_strategy="goss", top_rate=.2, other_rate=.1),
        "dart": dict(boosting_type="dart"),
        "quantized": dict(use_quantized_grad=True),
        "constraints": dict(monotone_constraints=[1, 0, 0], interaction_constraints=[[0], [1, 2]])
    }.items():
        train = lgb.Dataset(x[:600], y[:600], free_raw_data=False)
        valid = lgb.Dataset(x[600:], y[600:], reference=train)
        model = lgb.train({**params, **options}, train, 30, valid_sets=[valid], feval=mae)
        results[name] = float(model.best_score["valid_0"]["absolute_error"])
        if name != "constraints":
            continue
        more = lgb.train({**params, **options}, train, 5, init_model=model)
    results["continued_rounds"] = more.current_iteration()
    grid = np.zeros((50, 3))
    grid[:, 0] = np.linspace(-3, 3)
    assert np.all(np.diff(more.predict(grid, num_threads=1)) >= -1e-10)
    return results


if __name__ == "__main__":
    save(OUT / "advanced.json", run())
