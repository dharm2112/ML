from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT / "production"), str(ROOT / "from-scratch")])
from segments import OUT, FIG, save
from sklearn.datasets import make_blobs
from sklearn.mixture import BayesianGaussianMixture

if __name__ == "__main__":
    x, _ = make_blobs(n_samples=500, centers=3, random_state=42)
    m = GaussianMixture(n_components=3, random_state=42).fit(x)
    p = m.predict_proba(x)
    samples, source = m.sample(10)
    bayes = BayesianGaussianMixture(n_components=8, max_iter=500, random_state=42).fit(x)
    save("library.json", dict(weights=m.weights_.tolist(), means=m.means_.tolist(),
                              covariances=m.covariances_.tolist(), precisions=m.precisions_.tolist(),
                              converged=bool(m.converged_), n_iter=int(m.n_iter_),
                              lower_bound=m.lower_bound_, score=m.score(x),
                              bayesian_weights=bayes.weights_.tolist(),
                              bayesian_converged=bool(bayes.converged_)))
    pd.DataFrame(p, columns=["p0", "p1", "p2"]).assign(
        x=x[:, 0], y=x[:, 1], component=m.predict(x), log_density=m.score_samples(x)
    ).to_csv(OUT / "memberships.csv", index=False)
    pd.DataFrame(samples, columns=["x", "y"]).assign(source=source).to_csv(OUT / "samples.csv", index=False)
