"""Inspect classic sklearn attributes and staged validation predictions."""
from pathlib import Path
from time import perf_counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris, make_friedman1
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor


def classification():
    X, y = load_iris(return_X_y=True)
    a, b, c, d = train_test_split(X, y, stratify=y, random_state=42)
    m = GradientBoostingClassifier(n_estimators=5, warm_start=True, subsample=.8, random_state=42)
    m.fit(a, c)
    m.set_params(n_estimators=15).fit(a, c)
    print("Raw, probability, label, truth", m.decision_function(b[:2]), m.predict_proba(b[:2]),
          m.predict(b[:2]), d[:2])
    print("Stage accuracy", [np.mean(v == d) for v in m.staged_predict(b)])
    print("Stage 1 probabilities", next(m.staged_predict_proba(b))[0])
    print("Trees, importances", m.estimators_.shape, m.feature_importances_)
    print("In-bag losses and OOB changes", m.train_score_[:3], m.oob_improvement_[:3])


def regression():
    X, y = make_friedman1(900, noise=2., random_state=42)
    a, b, c, d = train_test_split(X, y, random_state=42)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for rate in [.01, .1, .5]:
        m = GradientBoostingRegressor(learning_rate=rate, n_estimators=120, random_state=42).fit(a, c)
        for x, target, style in [(a, c, "--"), (b, d, "-")]:
            curve = [mean_squared_error(target, v) for v in m.staged_predict(x)]
            line, = axes[0, 0].plot(range(1, 121), curve, style,
                                   color={.01:"C0", .1:"C1", .5:"C2"}[rate],
                                   label=str(rate) if style == "-" else None)
        print("Rate, minimum validation MSE stage", rate, np.argmin(curve) + 1)
    axes[0, 0].set(title="Dashed training and solid validation", xlabel="Stages", ylabel="MSE")
    axes[0, 0].legend(title="Rate")
    depths = [1, 2, 4, 8]
    for x, target, name in [(a, c, "Train"), (b, d, "Validation")]:
        errors = []
        for depth in depths:
            tree = DecisionTreeRegressor(max_depth=depth, random_state=42).fit(a, c - c.mean())
            errors.append(mean_squared_error(target, c.mean() + tree.predict(x)))
        axes[0, 1].plot(depths, errors, "o-", label=name)
    axes[0, 1].set(title="First residual tree", xlabel="Depth", ylabel="MSE")
    axes[0, 1].legend()
    fractions = [.4, .6, .8, 1.]
    for rate in [.05, .2]:
        errors, times = [], []
        for fraction in fractions:
            model = GradientBoostingRegressor(n_estimators=60, learning_rate=rate,
                                               subsample=fraction, random_state=42)
            start = perf_counter()
            model.fit(a, c)
            times.append(perf_counter() - start)
            errors.append(mean_squared_error(d, model.predict(b)))
        for ax, values, label in zip(axes[1], [errors, times], ["Validation MSE", "Fit seconds"]):
            ax.plot(fractions, values, "o-", label=f"Rate {rate}")
            ax.set(xlabel="Fraction sampled", ylabel=label)
            ax.legend()
    out = Path(__file__).resolve().parents[1] / "outputs" / "visualizations"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "regularization.png", dpi=140)
    for params in [dict(max_depth=9), dict(max_depth=2, min_samples_leaf=8, max_features=.8,
                                          subsample=.8, n_iter_no_change=8, validation_fraction=.2)]:
        model = GradientBoostingRegressor(random_state=42, n_estimators=200, **params).fit(a, c)
        print(params, model.n_estimators_, "train/validation R2", model.score(a, c), model.score(b, d))


if __name__ == "__main__":
    classification()
    regression()
