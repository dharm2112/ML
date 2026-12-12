"""Seven deterministic headless figures: trees, boundaries, tuning, inspection."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris, load_breast_cancer, make_moons
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

OUT = Path(__file__).resolve().parent


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)


def main():
    iris = load_iris()
    forest = RandomForestClassifier(n_estimators=3, max_depth=2, random_state=42).fit(iris.data, iris.target)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for i, ax in enumerate(axes):
        plot_tree(forest.estimators_[i], feature_names=list(iris.feature_names), class_names=list(iris.target_names), filled=True, ax=ax, fontsize=7)
        ax.set_title(f"Bootstrap tree {i + 1} (depth <= 2)")
    save(fig, "individual_trees.png")
    X, y = make_moons(n_samples=220, noise=0.26, random_state=42)
    xx, yy = np.meshgrid(np.linspace(-1.8, 2.8, 140), np.linspace(-1.2, 1.8, 140))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, model, title in zip(axes, [DecisionTreeClassifier(random_state=42), RandomForestClassifier(n_estimators=80, min_samples_leaf=3, random_state=42)], ["Single tree", "80 trees, min_samples_leaf=3"]):
        model.fit(X, y)
        z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        ax.contourf(xx, yy, z, alpha=0.25, cmap="coolwarm")
        ax.scatter(*X.T, c=y, s=12, cmap="coolwarm")
        ax.set(title=title, xlabel="Feature 1", ylabel="Feature 2")
    save(fig, "decision_boundaries.png")
    cv = StratifiedKFold(3, shuffle=True, random_state=42)
    counts = [5, 20, 60, 120]
    scores = np.array([cross_val_score(RandomForestClassifier(n_estimators=n, random_state=42), X, y, cv=cv) for n in counts])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(counts, scores.mean(axis=1), yerr=scores.std(axis=1), capsize=4)
    ax.set(xlabel="Number of trees", ylabel="CV accuracy", title="More trees: stabilization, not guaranteed improvement")
    save(fig, "tree_count.png")
    data = load_breast_cancer()
    a, b, c, d = train_test_split(data.data, data.target, stratify=data.target, random_state=42)
    choices = ["sqrt", "log2", 0.5, 1.0]
    means = [cross_val_score(RandomForestClassifier(n_estimators=40, max_features=m, random_state=42), a, c, cv=cv, scoring="f1_macro").mean() for m in choices]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([str(m) for m in choices], means)
    ax.set(xlabel="max_features", ylabel="CV macro F1", title="Feature sampling: validate the strength/diversity trade-off", ylim=(0, 1))
    save(fig, "max_features.png")
    model = RandomForestClassifier(n_estimators=80, random_state=42).fit(a, c)
    perm = permutation_importance(model, b, d, scoring="f1_macro", n_repeats=5, random_state=42)
    order = np.argsort(model.feature_importances_)[-8:]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    names = data.feature_names[order]
    axes[0].barh(names, model.feature_importances_[order])
    axes[0].set(title="Training impurity importance", xlabel="Normalized MDI")
    axes[1].barh(names, perm.importances_mean[order], xerr=perm.importances_std[order])
    axes[1].set(title="Holdout permutation importance", xlabel="Macro F1 decrease (mean +/- std)")
    save(fig, "feature_importance.png")
    rng = np.random.default_rng(42)
    X = rng.uniform(0, 6, size=(180, 2))
    y = np.sin(X[:, 0]) + 0.3 * X[:, 1] + rng.normal(0, 0.15, len(X))
    reg = RandomForestRegressor(n_estimators=60, min_samples_leaf=3, random_state=42).fit(X, y)
    fig, ax = plt.subplots(figsize=(7, 4))
    PartialDependenceDisplay.from_estimator(reg, X, [0], kind="both", subsample=30, random_state=42, ax=ax)
    ax.set_title("PDP (average) and ICE (individual rows)")
    save(fig, "pdp_ice.png")
    grid = np.linspace(0, 6, 200)
    query = np.c_[grid, np.full(200, 3.0)]
    fig, ax = plt.subplots(figsize=(7, 4))
    for tree in reg.estimators_[:5]:
        ax.plot(grid, tree.predict(query), color="gray", alpha=0.25)
    ax.plot(grid, reg.predict(query), label="Forest mean", linewidth=2)
    ax.plot(grid, np.sin(grid) + 0.9, "--", label="Generating function at feature 2 = 3")
    ax.set(xlabel="Feature 1 (feature 2 fixed at 3)", ylabel="Prediction", title="Regression aggregation: five trees and the forest mean")
    ax.legend()
    save(fig, "regression_aggregation.png")
    print("Saved seven figures to", OUT)


if __name__ == "__main__":
    main()
