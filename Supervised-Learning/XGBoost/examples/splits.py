"""Compare candidate cuts, Hessian-weighted ranks and missing directions."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier, XGBRegressor


def weighted_cuts(values, weights, bins):
    order = np.argsort(values)
    mass = np.cumsum(weights[order])
    ranks = np.arange(1, bins) * mass[-1] / bins
    return np.unique(values[order[np.searchsorted(mass, ranks)]])


if __name__ == "__main__":
    x = np.linspace(0, 10, 60)
    y = (x > 6.2).astype(float)
    cuts = weighted_cuts(x, np.where(x > 6, 3., 1.), 4)
    bins = np.searchsorted(cuts, x, side="left")
    g, h = .5 - y, np.ones_like(y)
    print("Cuts", cuts, "G", np.bincount(bins, weights=g), "H", np.bincount(bins, weights=h))
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    ax.scatter(x, bins, c=bins, cmap="viridis")
    for cut in cuts:
        ax.axvline(cut, ls=":", color="gray")
    ax.set(xlabel="Feature value", ylabel="Bin", title="Four bins with triple weight above six")
    out = Path(__file__).resolve().parents[1] / "outputs"
    out.mkdir(exist_ok=True)
    (out / "visualizations").mkdir(exist_ok=True, parents=True)
    fig.savefig(out / "visualizations" / "bins.png", dpi=140)
    for method in ["exact", "approx", "hist"]:
        options = {} if method == "exact" else {"max_bin": 4}
        m = XGBRegressor(n_estimators=1, max_depth=1, tree_method=method, n_jobs=2, **options)
        m.fit(x[:, None], y)
        print(method, m.get_booster().get_dump()[0])
    X = x[:, None].copy()
    X[::5] = np.nan
    test = np.arange(len(X)) % 3 == 0
    imp = SimpleImputer(strategy="median").fit(X[~test])
    for name, A in [("native", X), ("imputed", imp.transform(X))]:
        m = XGBRegressor(n_estimators=10, max_depth=2, n_jobs=2).fit(A[~test], y[~test])
        root = json.loads(m.get_booster().get_dump(dump_format="json")[0])
        print(name, "MAE", abs(m.predict(A[test])-y[test]).mean(), "missing child", root["missing"])
    words = CountVectorizer()
    csr = words.fit_transform(["red apple", "ripe apple", "green apple", "apple fruit",
                               "train ticket", "bus ticket", "return ticket", "ticket office"])
    model = XGBClassifier(n_jobs=2, min_child_weight=.1).fit(csr, [0]*4 + [1]*4)
    print("CSR training, CSC prediction", model.predict(words.transform(["ripe fruit", "bus ticket"]).tocsc()))
