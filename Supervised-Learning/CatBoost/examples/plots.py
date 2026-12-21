"""Rebuild the figures after training the churn model."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from churn import DATA, OUT, Predictor, features


def plot():
    folder = OUT / "visualizations"
    folder.mkdir(exist_ok=True, parents=True)
    report = json.loads((OUT / "churn.json").read_text())
    fig, (ax, bar) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for key, values in report["history"].items():
        curve = values["Logloss"]
        ax.plot(np.arange(1, len(curve)+1), curve, label=key)
    ax.axvline(report["rounds"], color="gray", linestyle="--", label="Best validation")
    ax.set(title="Selecting the tree count", xlabel="Trees", ylabel="Log loss")
    ax.legend()
    bar.barh(["Tenure", "Charge", "Calls", "Contract"], report["mean_abs_shap"], color="#087e83")
    bar.set(title="Average contribution magnitude", xlabel="Mean absolute SHAP (log odds)")
    fig.savefig(folder / "learning.png", dpi=150)
    plt.close(fig)

    model = Predictor().model
    test = features(pd.read_csv(DATA / "churn_test.csv"))
    grid = np.linspace(*test.monthly_charge.quantile([.05, .95]), 25)
    pdp = [model.predict_proba(test.assign(monthly_charge=v), thread_count=1)[:, 1].mean()
           for v in grid]
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    ax.plot(grid, pdp, "o-", color="#136b91", markersize=4)
    ax.set(title="Churn partial dependence", xlabel="Monthly charge",
           ylabel="Average predicted probability")
    ax.grid(alpha=.2)
    fig.savefig(folder / "dependence.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
