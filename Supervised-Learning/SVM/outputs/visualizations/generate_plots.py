"""Generate eight figures without a GUI."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons, make_circles, load_iris
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay
from sklearn.svm import SVC, SVR

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path[:0] = [str(ROOT / "from-scratch"), str(ROOT / "production")]
from linear_svm import LinearSVMScratch, hinge_loss
from src.data_loader import load_split
from src.utils import load_model


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / (name + ".png"), dpi=130)
    plt.close(fig)


def surface(ax, X, y, model, title):
    lo, hi = X.min(axis=0) - 0.4, X.max(axis=0) + 0.4
    gx, gy = np.meshgrid(*[np.linspace(a, b, 125) for a, b in zip(lo, hi)])
    points = np.c_[gx.ravel(), gy.ravel()]
    ax.contourf(gx, gy, model.predict(points).reshape(gx.shape), alpha=0.18, cmap="coolwarm")
    ax.scatter(*X.T, c=y, cmap="coolwarm", s=12, edgecolors="k", linewidths=0.2)
    ax.set_title(title)


def main():
    X = np.array([[-2, 0], [-1, 1], [-1, -1], [1, 1], [1, -1], [2, 0]])
    y = np.repeat([0, 1], 3)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, model, title in zip(axes, [LinearSVMScratch(), SVC(kernel="linear", C=100)],
                                ["NumPy margin candidates", "SVC support vectors"]):
        model.fit(X, y)
        surface(ax, X, y, model, title)
        indices = model.margin_indices_ if hasattr(model, "margin_indices_") else model.support_
        ax.scatter(*X[indices].T, s=100, facecolors="none", edgecolors="black")
        gx, gy = np.meshgrid(np.linspace(-2.4, 2.4, 90), np.linspace(-1.4, 1.4, 90))
        scores = model.decision_function(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
        ax.contour(gx, gy, scores, levels=[-1, 0, 1], colors="black", linestyles=["--", "-", "--"])
    save(fig, "margin")
    m = np.linspace(-2, 3, 300)
    fig, ax = plt.subplots(figsize=(7, 4))
    hinge = hinge_loss(np.ones_like(m), m)
    for loss, label in [(hinge, "Hinge"), (hinge**2, "Squared hinge"), (np.logaddexp(0, -m), "Logistic"), ((m <= 0).astype(float), "Zero-one (tie counted wrong)")]:
        ax.plot(m, loss, label=label)
    ax.set(xlabel="Signed functional margin", ylabel="Loss")
    ax.legend()
    save(fig, "losses")
    X, y = make_circles(n_samples=140, noise=0.06, factor=0.4, random_state=42)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    surface(axes[0], X, y, SVC(kernel="linear").fit(X, y), "Linear boundary in input space")
    axes[1].scatter(X[:, 0], (X**2).sum(axis=1), c=y, cmap="coolwarm", s=14)
    axes[1].axhline(0.55, color="black", linestyle="--")
    axes[1].set(xlabel="First coordinate", ylabel="Squared radius", title="Explicit radial feature")
    save(fig, "mapping")
    X, y = make_moons(n_samples=160, noise=0.22, random_state=42)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for ax, kernel in zip(axes.flat, ["linear", "poly", "rbf", "sigmoid"]):
        surface(ax, X, y, SVC(kernel=kernel, C=3).fit(X, y), kernel)
    save(fig, "kernels")
    fig, axes = plt.subplots(3, 3, figsize=(10, 8))
    for row, C in enumerate([0.1, 1, 100]):
        for col, gamma in enumerate([0.1, 1, 20]):
            surface(axes[row, col], X, y, SVC(C=C, gamma=gamma).fit(X, y), f"C = {C}, gamma = {gamma}")
    save(fig, "c_gamma")
    X, y = load_iris(return_X_y=True)
    X = X[:, 2:]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, kernel in zip(axes, ["linear", "rbf"]):
        surface(ax, X, y, SVC(kernel=kernel).fit(X, y), "Iris · " + kernel)
        ax.set(xlabel="Petal length (cm)", ylabel="Petal width (cm)")
    save(fig, "iris")
    x = np.linspace(0, 6, 75)[:, None]
    target = np.sin(x[:, 0]) + np.random.default_rng(42).normal(0, 0.15, len(x))
    reg = SVR(C=4, epsilon=0.18).fit(x, target)
    p = reg.predict(x)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(x[:, 0], p-reg.epsilon, p+reg.epsilon, alpha=0.2, label="Epsilon tube")
    ax.plot(x[:, 0], p, label="RBF SVR")
    ax.scatter(x[:, 0], target, s=10)
    ax.scatter(x[reg.support_, 0], target[reg.support_], s=50, facecolors="none", edgecolors="red", label="Support vectors")
    ax.legend()
    save(fig, "svr")
    _, X, _, y = load_split()
    scores = load_model()["model"].predict_proba(X)[:, 1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    roc = RocCurveDisplay.from_predictions(y, scores, ax=axes[0])
    pr = PrecisionRecallDisplay.from_predictions(y, scores, ax=axes[1])
    axes[0].legend([roc.line_], [f"ROC AUC = {roc.roc_auc:.4f}"])
    axes[1].legend([pr.line_], [f"Average precision = {pr.average_precision:.4f}"])
    save(fig, "evaluation")


if __name__ == "__main__":
    main()
