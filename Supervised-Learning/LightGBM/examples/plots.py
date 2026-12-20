import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).resolve().parents[1] / "outputs"
report = json.loads((out / "churn.json").read_text())
folder = out / "visualizations"
folder.mkdir(exist_ok=True)
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for name, history in report["history"].items():
    values = history["binary_logloss"]
    left.plot(np.arange(1, len(values)+1), values, label=name)
left.axvline(report["rounds"], color="gray", linestyle="--", label="Selected round")
left.set(xlabel="Boosting round", ylabel="Log loss", title="When should we stop?")
left.legend()
right.barh(["Tenure", "Charge", "Calls", "Contract"], report["mean_abs_shap"], color="#147d76")
right.set(xlabel="Mean absolute SHAP value (log odds)", title="Which features moved predictions?")
fig.savefig(folder / "churn.png", dpi=150)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
for ax, title, vals in zip(axes, ["Four distinct values", "Two bins"], [[4, 2, -2, -4], [6, -6]]):
    ax.bar(range(len(vals)), vals, color=["#26769e" if v>0 else "#d36a36" for v in vals])
    ax.set(xticks=range(len(vals)), xticklabels=["1","2","3","4"] if len(vals)==4 else ["1 and 2","3 and 4"],
           ylabel="Sum of gradients", title=title, ylim=(-7, 7))
    ax.axhline(0, color="black", linewidth=.7)
fig.savefig(folder / "bins.png", dpi=150)
plt.close(fig)
