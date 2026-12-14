"""Regenerate teaching figures without opening a window."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             RocCurveDisplay)
from sklearn.model_selection import learning_curve
from sklearn.naive_bayes import GaussianNB

from projects import OUTPUT, CV, SEED, medical_data, split
from src.preprocessing import pipeline

FOLDER = OUTPUT / "visualizations"


def save(fig, name):
    FOLDER.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FOLDER / (name + ".png"), dpi=150)
    plt.close(fig)


def intuition():
    iris = load_iris()
    model = GaussianNB().fit(iris.data, iris.target)
    x = np.linspace(0, 8, 500)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for name, mean, v in zip(iris.target_names, model.theta_[:, 2], model.var_[:, 2]):
        ax.plot(x, np.exp(-.5 * (x - mean)**2 / v) / np.sqrt(2 * np.pi * v), label=name)
    ax.set(title="Iris petal length by species", xlabel="Petal length (cm)", ylabel="Fitted density")
    ax.legend()
    save(fig, "gaussian")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    a = np.linspace(0, 10, 201)
    for n in [0, 2, 8]:
        ax.plot(a, (n + a) / (10 + 4 * a), label=f"{n} occurrences")
    ax.axhline(.25, color="gray", ls="--", label="Uniform limit")
    ax.set(title="Ten tokens across four vocabulary entries", xlabel="Alpha", ylabel="Term probability")
    ax.legend()
    save(fig, "smoothing")


def evaluation():
    train, test, labels, truth = split()
    model = pipeline().fit(train, labels)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    ConfusionMatrixDisplay.from_estimator(model, test, truth, ax=axes[0], colorbar=False, cmap="Blues")
    messages = ["team meeting", "zzunknown", "claim a cash prize"]
    axes[1].barh(messages, model.predict_proba(messages)[:, 1], color="#187d76")
    axes[1].axvline(.25, color="black", ls="--", label="Training prior")
    axes[1].set(xlim=(0, 1), xlabel="Estimated spam probability")
    axes[1].legend(loc="lower right")
    fig.suptitle("Spam baseline with add-one smoothing")
    save(fig, "spam")

    train, test, labels, truth = medical_data()
    nb = GaussianNB().fit(train, labels)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    RocCurveDisplay.from_estimator(nb, test, truth, ax=axes[0])
    PrecisionRecallDisplay.from_estimator(nb, test, truth, ax=axes[1])
    fig.suptitle("Wisconsin holdout with malignant as the positive class")
    save(fig, "ranking")

    sizes, fit, valid = learning_curve(GaussianNB(), train, labels, cv=CV,
                                       shuffle=True, random_state=SEED,
                                       scoring="f1_macro", train_sizes=[.2, .4, .6, .8, 1.])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for values, name in [(fit, "Training"), (valid, "Validation")]:
        mean, std = values.mean(axis=1), values.std(axis=1)
        line, = ax.plot(sizes, mean, "o-", label=name)
        ax.fill_between(sizes, mean - std, mean + std, alpha=.13, color=line.get_color())
    ax.set(title="GaussianNB on Wisconsin training folds", xlabel="Training examples", ylabel="Macro F1")
    ax.legend()
    save(fig, "learning")


if __name__ == "__main__":
    intuition()
    evaluation()
