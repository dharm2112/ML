from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from em import Mixture, clouds, gaussian, expectation, START, LINE

if __name__ == "__main__":
    x, _ = clouds()
    model = Mixture(3).fit(x)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    a, b, c, d = axes.flat
    grid = np.linspace(-5, 5, 300)
    curves = [.5 * gaussian(grid, m, 1) for m in (-1, 1)]
    for curve in curves:
        a.plot(grid, curve, "--")
    a.plot(grid, sum(curves), color="black", label="Mixture")
    a.legend()
    a.set(title="Starting densities", xlabel="x", ylabel="Density")
    r, _ = expectation(LINE, *START)
    b.bar(LINE[:, 0], r[:, 0], label="Left")
    b.bar(LINE[:, 0], r[:, 1], bottom=r[:, 0], label="Right")
    b.set(title="First E-step", xlabel="Observation", ylabel="Responsibility")
    b.legend(loc="center")
    c.scatter(*x.T, c=model.predict(x), cmap="viridis", s=7, alpha=.55)
    for m, cov in zip(model.means, model.covariances):
        values, vectors = np.linalg.eigh(cov)
        angle = np.degrees(np.arctan2(*vectors[::-1, 1]))
        c.add_patch(Ellipse(m, *4*np.sqrt(values[::-1]), angle=angle, fill=False, lw=2))
    c.set_aspect("equal")
    c.set_title("Two standard deviations along each axis")
    d.plot(model.history)
    d.set(title="EM on the same 600 observations", xlabel="Update", ylabel="Mean log density")
    folder = Path(__file__).resolve().parents[1] / "outputs/visualizations"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "em.png", dpi=130)
