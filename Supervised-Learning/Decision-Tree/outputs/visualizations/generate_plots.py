"""Headless, reproducible tree, boundary, depth, learning and pruning figures."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris, make_moons
from sklearn.model_selection import StratifiedKFold, cross_validate, learning_curve, train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree

OUT = Path(__file__).resolve().parent


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)


def main():
    data = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, stratify=data.target, random_state=42)
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=2, random_state=42).fit(X_train, y_train)
    fig, ax = plt.subplots(figsize=(14, 7))
    plot_tree(tree, feature_names=list(data.feature_names), class_names=list(data.target_names), filled=True, rounded=True, ax=ax, fontsize=9)
    ax.set_title("Complete Iris tree (training constrained to depth 3)")
    save(fig, "iris_tree.png")
    X, y = make_moons(n_samples=240, noise=0.26, random_state=42)
    xx, yy = np.meshgrid(np.linspace(-1.8, 2.8, 140), np.linspace(-1.2, 1.8, 140))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for ax, depth in zip(axes, [1, 4, None]):
        model = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X, y)
        z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        ax.contourf(xx, yy, z, alpha=0.25, cmap="coolwarm")
        ax.scatter(*X.T, c=y, s=12, cmap="coolwarm", edgecolor="k", linewidth=0.2)
        ax.set(title=f"max_depth = {depth}", xlabel="Feature 1", ylabel="Feature 2")
    save(fig, "decision_boundaries.png")
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    depths = range(1, 13)
    results = [cross_validate(DecisionTreeClassifier(max_depth=d, random_state=42), X, y, cv=cv, return_train_score=True) for d in depths]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(list(depths), [r["train_score"].mean() for r in results], label="Training")
    ax.plot(list(depths), [r["test_score"].mean() for r in results], label="Cross-validation")
    ax.set(xlabel="Maximum depth", ylabel="Mean accuracy", title="Depth controls bias and variance")
    ax.legend()
    save(fig, "depth_comparison.png")
    sizes, training, validation = learning_curve(DecisionTreeClassifier(max_depth=4, random_state=42), X, y,
                                                cv=cv, train_sizes=np.linspace(0.2, 1, 5), shuffle=True, random_state=42)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sizes, training.mean(axis=1), "o-", label="Training")
    ax.plot(sizes, validation.mean(axis=1), "o-", label="Cross-validation")
    ax.set(xlabel="Training rows per fold", ylabel="Mean accuracy", title="Learning curve (maximum depth 4)")
    ax.legend()
    save(fig, "learning_curve.png")
    alphas = np.r_[0, np.logspace(-4, -0.5, 20)]
    leaves, train_scores, test_scores = [], [], []
    # Dedicated illustrative split; not used to select the production model.
    a, b, c, d = train_test_split(X, y, stratify=y, random_state=42)
    for alpha in alphas:
        model = DecisionTreeClassifier(ccp_alpha=alpha, random_state=42).fit(a, c)
        leaves.append(model.get_n_leaves())
        train_scores.append(model.score(a, c))
        test_scores.append(model.score(b, d))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(alphas, leaves, "o-")
    axes[0].set(ylabel="Leaf count", title="Cost-complexity pruning")
    axes[1].plot(alphas, train_scores, label="Training")
    axes[1].plot(alphas, test_scores, label="Illustrative validation split")
    axes[1].set(ylabel="Accuracy", title="Pruning trades fit for simplicity")
    axes[1].legend()
    for ax in axes:
        ax.set_xscale("symlog", linthresh=0.0001)
        ax.set_xlabel("ccp_alpha")
    save(fig, "pruning.png")
    rng = np.random.default_rng(42)
    x = np.sort(rng.uniform(0, 6, 80))[:, None]
    target = np.sin(x[:, 0]) + rng.normal(0, 0.15, len(x))
    grid = np.linspace(0, 6, 300)[:, None]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(x[:, 0], target, s=12, label="Training samples")
    for depth in [2, 5]:
        model = DecisionTreeRegressor(max_depth=depth, random_state=42).fit(x, target)
        ax.plot(grid[:, 0], model.predict(grid), label=f"Depth {depth}")
    ax.set(xlabel="Feature", ylabel="Target", title="Regression trees predict leaf constants")
    ax.legend()
    save(fig, "regression.png")
    print("Saved six figures to", OUT)


if __name__ == "__main__":
    main()
