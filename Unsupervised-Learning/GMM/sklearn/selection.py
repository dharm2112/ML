from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT / "production"), str(ROOT / "from-scratch")])
from segments import OUT, FIG, save
from em import clouds
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.model_selection import train_test_split

TYPES = ("spherical", "diag", "tied", "full")


def evaluate(m, x, y, test):
    labels = m.predict(x)
    silhouette = silhouette_score(x, labels) if 1 < len(set(labels)) < len(x) else None
    return dict(k=m.n_components, covariance=m.covariance_type, aic=m.aic(x), bic=m.bic(x),
                train=m.score(x), validation=m.score(test), silhouette=silhouette,
                ari=adjusted_rand_score(y, labels), nmi=normalized_mutual_info_score(y, labels),
                converged=m.converged_, iterations=m.n_iter_)


def compare():
    data, truth = clouds()
    x, test, y, _ = train_test_split(data, truth, random_state=42, test_size=.2)
    FIG.mkdir(parents=True, exist_ok=True)
    u, v = np.meshgrid(np.linspace(-6, 6, 200), np.linspace(-4, 6, 160))
    grid = np.column_stack([u.ravel(), v.ravel()])
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained", sharex=True, sharey=True)
    rows = []
    for kind, ax in zip(TYPES, axes.flat):
        for k in range(1, 8):
            m = GaussianMixture(k, covariance_type=kind, n_init=5, random_state=42).fit(x)
            rows.append(evaluate(m, x, y, test))
            if k == 3:
                p = m.predict_proba(grid)
                ax.contourf(u, v, p.argmax(1).reshape(u.shape), levels=[-.5,.5,1.5,2.5],
                            cmap="viridis", alpha=.22)
                ax.contour(u, v, m.score_samples(grid).reshape(u.shape),
                           levels=[-7,-5,-4,-3], colors="slategray", linewidths=.9)
                ax.scatter(*x.T, c=m.predict(x), s=6, cmap="viridis")
                ax.set_title(kind)
    fig.savefig(FIG / "boundaries.png", dpi=130)
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "selection.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, key in zip(axes, ["aic", "bic"]):
        for kind, group in results.groupby("covariance"):
            ax.plot(group.k, group[key], "o-", label=kind)
        ax.set(xlabel="Components", ylabel=key.upper())
        ax.legend()
    fig.savefig(FIG / "criteria.png", dpi=130)
    print(results.loc[results.bic.idxmin()])
    rows = []
    for strategy in ("random", "kmeans"):
        for starts in (1, 5):
            for seed in (0, 1, 42):
                m = GaussianMixture(3, init_params=strategy, n_init=starts, random_state=seed).fit(x)
                rows.append(dict(strategy=strategy, starts=starts, seed=seed, **evaluate(m, x, y, test)))
    pd.DataFrame(rows).to_csv(OUT / "initialization.csv", index=False)


if __name__ == "__main__":
    compare()
