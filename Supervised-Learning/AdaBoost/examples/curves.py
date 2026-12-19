"""Inspect weight concentration, validation stages and data size."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import learning_curve, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT / "production"), str(ROOT / "from-scratch")])
from boost import Boost
from loan import OUT, classifier, data


def plot():
    folder = OUT / "visualizations"
    folder.mkdir(parents=True, exist_ok=True)
    toy = Boost().fit(np.arange(1, 6)[:, None], [-1, -1, 1, -1, 1])
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    image = ax.imshow(toy.weights, cmap="Blues", aspect="auto", vmin=0, vmax=.65)
    for (i, j), w in np.ndenumerate(np.array(toy.weights)):
        ax.text(j, i, f"{w:.3f}", ha="center", va="center", color="white" if w > .38 else "black")
    ax.set(xticks=range(5), xticklabels=range(1, 6), yticks=range(4),
           xlabel="Sample", ylabel="Rounds completed", title="Where does the next stump focus?")
    fig.savefig(folder / "weights.png", dpi=150)
    plt.close(fig)

    x, _, y, _ = data()
    train, valid, labels, truth = train_test_split(x, y, stratify=y, random_state=42)
    model = classifier(rounds=80).fit(train, labels)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for features, target, name in [(train, labels, "Training"), (valid, truth, "Validation")]:
        scores = [np.mean(pred == target) for pred in model.staged_predict(features)]
        axes[0].plot(np.arange(len(scores)) + 1, scores, label=name)
    axes[0].set(xlabel="Trees", ylabel="Accuracy", title="Adding stumps")
    sizes, fit, held = learning_curve(classifier(), x, y, cv=3, shuffle=True,
                                     random_state=42, error_score="raise")
    for scores, name in [(fit, "Training"), (held, "Validation")]:
        axes[1].plot(sizes, scores.mean(axis=1), "o-", label=name)
    axes[1].set(xlabel="Training rows per fold", title="Adding data at 40 stumps")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
    fig.savefig(folder / "curves.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
