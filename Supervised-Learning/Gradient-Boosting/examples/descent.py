"""Minimize the mean half squared distance to four observations."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def descend(size, rate=.25):
    rng = np.random.default_rng(42)
    y = np.array([2., 4., 8., 10.])
    w = 0.
    history = []
    for _ in range(30):
        history.append(((y - w)**2).mean() / 2)
        batch = rng.choice(y, size, replace=False)
        w -= rate * (w - batch).mean()
    return w, history


if __name__ == "__main__":
    for size in [1, 2, 4]:
        w, history = descend(size)
        print(size, "final estimate", w)
        plt.plot(history, label=f"Batch size {size}")
    plt.axhline(5, ls=":", color="black", label="Minimum")
    plt.xlabel("Updates")
    plt.ylabel("Mean half squared loss")
    plt.legend()
    out = Path(__file__).resolve().parents[1] / "outputs" / "visualizations"
    out.mkdir(parents=True, exist_ok=True)
    plt.savefig(out / "descent.png", dpi=140)
