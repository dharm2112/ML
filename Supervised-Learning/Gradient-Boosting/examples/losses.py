"""Each function returns loss and negative derivative with respect to raw scores."""
from pathlib import Path
import numpy as np


def regression(r, delta=1., q=.8):
    a = np.abs(r)
    return {
        "MSE": (r**2, 2*r),
        "MAE": (a, np.sign(r)),
        "Huber": (np.where(a <= delta, r**2 / 2, delta * (a - delta/2)),
                  np.clip(r, -delta, delta)),
        "Pinball": (np.maximum(q*r, (q-1)*r), np.where(r == 0, 0., q - (r < 0))),
    }


def binary(y, z):
    margin = (2*y - 1) * z
    return {
        "Log": (np.logaddexp(0, z) - y*z, y - np.exp(-np.logaddexp(0, -z))),
        "Exponential": (np.exp(-margin), (2*y - 1) * np.exp(-margin))
    }


def multiclass(one_hot, scores):
    shifted = scores - scores.max(axis=1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return -(one_hot * logp).sum(axis=1), one_hot - np.exp(logp)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("Regression at residual 2", regression(np.array([2.])))
    print("Positive at zero", binary(1, np.array([0.])))
    print("Three classes", multiclass(np.array([[0, 1, 0]]), np.zeros((1, 3))))
    z = np.linspace(-2, 2, 301)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for row, curves in enumerate([regression(-z), binary(1, z)]):
        for col, title in enumerate(["Loss", "Negative gradient"]):
            ax = axes[row, col]
            for name, pair in curves.items():
                ax.plot(z, pair[col], label=name)
            ax.set(title=title, xlabel=["Prediction for y = 0", "Logit for y = 1"][row])
            ax.legend(fontsize=8)
    out = Path(__file__).resolve().parents[1] / "outputs" / "visualizations"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "losses.png", dpi=140)
