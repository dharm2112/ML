"""Compare a manually averaged bootstrap ensemble and residual fitting."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.tree import DecisionTreeRegressor


def compare():
    rng = np.random.default_rng(42)
    X = np.linspace(-3, 3, 80)[:, None]
    y = np.sin(X[:, 0]) + rng.normal(0, .12, len(X))
    score = np.full_like(y, y.mean())
    independent = []
    fig, axes = plt.subplots(3, 3, figsize=(11, 7), sharex=True, layout="constrained")
    for stage in range(1, 4):
        idx = rng.integers(len(X), size=len(X))
        independent.append(DecisionTreeRegressor(max_depth=2, random_state=stage)
                           .fit(X[idx], y[idx]).predict(X))
        residual = y - score
        step = DecisionTreeRegressor(max_depth=2, random_state=stage).fit(X, residual).predict(X)
        score += .5 * step
        print(stage, "MSE", np.mean((y - score)**2))
        for row, (target, prediction) in enumerate([(y, np.mean(independent, axis=0)),
                                                    (residual, step), (y, score)]):
            ax = axes[row, stage - 1]
            ax.scatter(X[:, 0], target, s=6, c="#68788c")
            ax.step(X[:, 0], prediction, where="mid", color="#007768", lw=2)
            ax.set_ylim(-1.5, 1.5)
        axes[0, stage - 1].set_title(f"After tree {stage}")
    for ax, label in zip(axes[:, 0], ["Bootstrap average", "Residual and fitted tree", "Boosted prediction"]):
        ax.set_ylabel(label)
    out = Path(__file__).resolve().parents[1] / "outputs" / "visualizations"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "stages.png", dpi=140)


if __name__ == "__main__":
    compare()
