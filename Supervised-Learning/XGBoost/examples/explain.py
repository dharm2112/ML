"""Exact TreeSHAP contributions on the churn model's raw log-odds scale."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb
from sklearn.inspection import permutation_importance

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from src.config import OUT
from src.data_loader import read
from src.predict import load
from src.preprocessing import prepare
from src.utils import save


def explain():
    model, _ = load()
    X, y = read("churn", "test")
    frame = prepare(X)
    matrix = xgb.DMatrix(frame, enable_categorical=True, nthread=2)
    booster = model.get_booster()
    values = booster.predict(matrix, pred_contribs=True)
    margins = booster.predict(matrix, output_margin=True)
    np.testing.assert_allclose(values.sum(axis=1), margins, atol=2e-6)
    names = frame.columns.to_numpy()
    phi = values[:, :-1]
    summary = {kind: booster.get_score(importance_type=kind)
               for kind in ["gain", "weight", "cover", "total_gain", "total_cover"]}
    def score(estimator, raw, truth):
        p = estimator.predict_proba(prepare(raw))[:, 1]
        return float(np.mean(truth*np.log(p.clip(1e-9)) + (1-truth)*np.log((1-p).clip(1e-9))))
    importance = permutation_importance(model, X, y, scoring=score, n_repeats=5, random_state=42)
    summary["permutation"] = dict(zip(X.columns, importance.importances_mean.tolist()))
    summary["row_zero"] = dict(base=float(values[0, -1]), contributions=dict(zip(names, phi[0].tolist())),
                               margin=float(margins[0]), probability=float(model.predict_proba(frame)[0, 1]),
                               actual=int(y.iloc[0]))
    OUT.mkdir(exist_ok=True)
    save(OUT / "importance.json", summary)
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
    order = np.argsort(abs(phi).mean(axis=0))
    for j, k in enumerate(order):
        axes[0].scatter(phi[:, k], j + rng.normal(0, .08, len(phi)), s=10, alpha=.6)
    axes[0].set(yticks=range(len(names)), yticklabels=names[order], title="SHAP summary",
                xlabel="Change in log odds")
    axes[0].axvline(0, color="gray", lw=.8)
    axes[1].scatter(frame.support_calls, phi[:, 2], c=frame.tenure_months, cmap="viridis")
    axes[1].set(title="SHAP dependence", xlabel="Support calls", ylabel="Change in log odds")
    fig.colorbar(axes[1].collections[0], ax=axes[1], label="Tenure in months")
    start = values[0, -1]
    for j, delta in enumerate(phi[0]):
        axes[2].barh(j, delta, left=start, color="#b74928" if delta > 0 else "#137e81")
        start += delta
    axes[2].set(yticks=range(len(names)), yticklabels=names, xlabel="Log odds",
                title=f"Row 0 waterfall · {values[0,-1]:.2f} to {start:.2f}")
    axes[2].invert_yaxis()
    (OUT / "visualizations").mkdir(exist_ok=True, parents=True)
    fig.savefig(OUT / "visualizations" / "shap.png", dpi=145)
    print(summary["row_zero"])


if __name__ == "__main__":
    explain()
