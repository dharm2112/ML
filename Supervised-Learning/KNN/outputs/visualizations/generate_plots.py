"""Create deterministic, headless plots for boundaries, K choice and regression."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent


def main():
    X, y = make_moons(n_samples=220, noise=0.22, random_state=42)
    xx, yy = np.meshgrid(np.linspace(-1.8, 2.7, 180), np.linspace(-1.1, 1.7, 180))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, k in zip(axes, [1, 9, 75]):
        model = make_pipeline(StandardScaler(), KNeighborsClassifier(k)).fit(X, y)
        z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        ax.contourf(xx, yy, z, alpha=0.25, cmap="coolwarm")
        ax.scatter(*X.T, c=y, s=12, cmap="coolwarm", edgecolor="k", linewidth=0.2)
        ax.set(title=f"K = {k}", xlabel="Feature 1", ylabel="Feature 2")
    fig.tight_layout()
    fig.savefig(OUT / "decision_boundaries.png", dpi=140)
    plt.close(fig)
    ks = list(range(1, 42, 2))
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    scores = np.array([cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(k)), X, y, cv=cv) for k in ks])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(ks, 1 - scores.mean(axis=1), yerr=scores.std(axis=1), capsize=3)
    ax.set(xlabel="K", ylabel="CV error (1 - accuracy)", title="Choose K on validation folds; bars = fold standard deviation")
    fig.tight_layout()
    fig.savefig(OUT / "choosing_k.png", dpi=140)
    plt.close(fig)
    rng = np.random.default_rng(42)
    X = np.sort(rng.uniform(0, 6, 65))[:, None]
    y = np.sin(X[:, 0]) + rng.normal(0, 0.15, len(X))
    grid = np.linspace(0, 6, 400)[:, None]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(X[:, 0], y, s=15, label="Training samples")
    for weights in ["uniform", "distance"]:
        model = KNeighborsRegressor(7, weights=weights).fit(X, y)
        ax.plot(grid[:, 0], model.predict(grid), label=weights)
    ax.set(xlabel="Feature", ylabel="Target", title="KNN regression: local averaging")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "regression.png", dpi=140)
    plt.close(fig)
    print("Saved three plots to", OUT)


if __name__ == "__main__":
    main()
