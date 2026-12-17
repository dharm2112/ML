"""Train three booster types, vary regularization and compare learning curves."""
from pathlib import Path
from time import perf_counter
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
from xgboost import XGBClassifier


def run():
    X, labels = load_wine(return_X_y=True)
    y = (labels == 0).astype(int)
    a, b, c, d = train_test_split(X, y, stratify=y, random_state=42)
    scaler = StandardScaler().fit(a)
    a, b = scaler.transform(a), scaler.transform(b)
    results = {}
    settings = {"base": {}, "L1": {"reg_alpha": 2}, "L2": {"reg_lambda": 8},
                "gamma": {"gamma": 3}, "rows": {"subsample": .7},
                "columns": {"colsample_bytree": .8, "colsample_bylevel": .8, "colsample_bynode": .8},
                "gradient": {"subsample": .7, "sampling_method": "gradient_based"},
                "dart": {"booster": "gbtree", "rate_drop": .15, "skip_drop": .1, "one_drop": True,
                         "sample_type": "weighted", "normalize_type": "forest"},
                "gblinear": {"booster": "gblinear", "updater": "coord_descent"}}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for name, params in settings.items():
        if name != "gblinear":
            params.update(tree_method="hist", max_depth=3)
        model = XGBClassifier(n_estimators=50, learning_rate=.12, random_state=42, n_jobs=2,
                              eval_metric="logloss", **params)
        start = perf_counter()
        model.fit(a, c, eval_set=[(a, c), (b, d)], verbose=False)
        result = dict(seconds=perf_counter()-start, accuracy=float(model.score(b, d)),
                      train_loss=float(log_loss(c, model.predict_proba(a))),
                      valid_loss=float(log_loss(d, model.predict_proba(b))))
        if name != "gblinear":
            trees = model.get_booster().trees_to_dataframe()
            result["leaves"] = int((trees.Feature == "Leaf").sum())
        results[name] = result
        if name in ("base", "gamma", "rows", "columns"):
            history = model.evals_result()
            axes[0].plot(range(1, 51), history["validation_1"]["logloss"], label=name)
            if name == "base":
                axes[0].plot(range(1, 51), history["validation_0"]["logloss"], "--", label="base train")
    axes[0].set(xlabel="Round", ylabel="Log loss", title="Stage validation")
    axes[0].legend(fontsize=8)
    for ax, values, parameter in [(axes[1], [1, 2, 3, 5, 7], "Depth"),
                                  (axes[2], [.25, .5, .75, 1.], "Training fraction")]:
        train, valid = [], []
        for value in values:
            idx = np.arange(len(c))
            depth = 3
            if parameter == "Depth":
                depth = value
            elif value < 1:
                idx, _ = train_test_split(idx, train_size=value, stratify=c, random_state=42)
            m = XGBClassifier(n_estimators=40, max_depth=depth, n_jobs=2, random_state=42)
            m.fit(a[idx], c[idx])
            train.append(m.score(a[idx], c[idx]))
            valid.append(m.score(b, d))
        ax.plot(values, train, "o-", label="Train")
        ax.plot(values, valid, "o-", label="Validation")
        ax.set(xlabel=parameter, ylabel="Accuracy")
        ax.legend()
    out = Path(__file__).resolve().parents[1] / "outputs"
    out.mkdir(exist_ok=True)
    (out / "visualizations").mkdir(exist_ok=True, parents=True)
    fig.savefig(out / "visualizations" / "curves.png", dpi=140)
    (out / "experiments.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    print({name: round(r["valid_loss"], 3) for name, r in results.items()})


if __name__ == "__main__":
    run()
