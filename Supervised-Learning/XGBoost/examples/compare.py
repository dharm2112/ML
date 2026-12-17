"""Compare models on one regression split and inspect the first tree."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import export_text
from xgboost import XGBRegressor


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    X = np.linspace(-3, 3, 160)[:, None]
    y = np.sin(X[:, 0]) + rng.normal(0, .12, len(X))
    test = np.arange(len(y)) % 4 == 0
    common = dict(max_depth=2, n_estimators=30, random_state=42)
    models = {"Forest": RandomForestRegressor(**common),
              "Gradient Boosting": GradientBoostingRegressor(**common, learning_rate=.15),
              "XGBoost": XGBRegressor(**common, learning_rate=.15, n_jobs=2)}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharey=True, layout="constrained")
    report = {}
    for ax, (name, m) in zip(axes, models.items()):
        m.fit(X[~test], y[~test])
        if name == "Forest":
            stages = [np.mean([t.predict(X) for t in m.estimators_[:k]], axis=0) for k in (1, 5, 30)]
            tree = export_text(m.estimators_[0])
        elif name == "Gradient Boosting":
            stages = [p for i, p in enumerate(m.staged_predict(X), 1) if i in (1, 5, 30)]
            tree = export_text(m.estimators_[0, 0])
        else:
            stages = [m.predict(X, iteration_range=(0, k)) for k in (1, 5, 30)]
            tree = m.get_booster().get_dump(with_stats=True)[0]
        pred = m.predict(X[test])
        report[name] = dict(mae=float(abs(pred-y[test]).mean()), predictions=pred[:4].tolist(),
                            actual=y[test][:4].tolist(), first_tree=tree)
        ax.scatter(X[test], y[test], s=10, c="#45617f", label="Held out")
        for k, p in zip([1, 5, 30], stages):
            ax.step(X[:, 0], p, where="mid", label=f"{k} trees")
        ax.set(title=name, xlabel="Feature")
    axes[0].set_ylabel("Response")
    axes[-1].legend(fontsize=8)
    out = Path(__file__).resolve().parents[1] / "outputs"
    out.mkdir(exist_ok=True)
    (out / "visualizations").mkdir(exist_ok=True, parents=True)
    fig.savefig(out / "visualizations" / "stages.png", dpi=140)
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print({k: v["mae"] for k, v in report.items()})
