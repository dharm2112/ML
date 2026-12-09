"""Generate Logistic Regression visualizations in outputs/visualizations/."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def plot_sigmoid_and_log_loss(out_dir: Path) -> None:
    """Plot Sigmoid function and Binary Cross-Entropy loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    z = np.linspace(-7, 7, 300)
    sig = 1.0 / (1.0 + np.exp(-z))
    axes[0].plot(z, sig, color="#1f77b4", linewidth=2.5, label=r"$\sigma(z) = \frac{1}{1+e^{-z}}$")
    axes[0].axhline(0.5, color="#d62728", linestyle="--", linewidth=1.2, label="Threshold = 0.5")
    axes[0].axvline(0.0, color="gray", linestyle=":", linewidth=1.2)
    axes[0].set_title("Sigmoid Function")
    axes[0].set_xlabel("Linear Score (z)")
    axes[0].set_ylabel("Predicted Probability")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    p = np.linspace(0.01, 0.99, 200)
    loss_y1 = -np.log(p)
    loss_y0 = -np.log(1.0 - p)
    axes[1].plot(p, loss_y1, color="#2ca02c", linewidth=2.2, label="Actual y = 1: -log(p)")
    axes[1].plot(p, loss_y0, color="#ff7f0e", linewidth=2.2, label="Actual y = 0: -log(1 - p)")
    axes[1].set_title("Binary Cross-Entropy (Log Loss)")
    axes[1].set_xlabel("Predicted Probability (p)")
    axes[1].set_ylabel("Log Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_dir / "sigmoid_and_log_loss.png", dpi=150)
    plt.close(fig)


def plot_threshold_and_roc(out_dir: Path, module_dir: Path) -> None:
    """Plot Precision/Recall/F1 vs threshold and ROC curve on Student Pass test set."""
    train_df = pd.read_csv(module_dir / "datasets" / "train.csv")
    test_df = pd.read_csv(module_dir / "datasets" / "test.csv")
    feature_cols = [c for c in train_df.columns if c != "passed"]

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
    ])
    pipe.fit(train_df[feature_cols], train_df["passed"])
    y_true = test_df["passed"].to_numpy()
    y_prob = pipe.predict_proba(test_df[feature_cols])[:, 1]

    thresholds = np.linspace(0.1, 0.9, 41)
    precisions = [precision_score(y_true, y_prob >= t, zero_division=0) for t in thresholds]
    recalls = [recall_score(y_true, y_prob >= t, zero_division=0) for t in thresholds]
    f1s = [f1_score(y_true, y_prob >= t, zero_division=0) for t in thresholds]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(thresholds, precisions, label="Precision", linewidth=2)
    axes[0].plot(thresholds, recalls, label="Recall", linewidth=2)
    axes[0].plot(thresholds, f1s, label="F1-score", linewidth=2, linestyle="--")
    axes[0].axvline(0.5, color="gray", linestyle=":", label="Default (0.5)")
    axes[0].set_title("Precision / Recall / F1 vs. Threshold")
    axes[0].set_xlabel("Classification Threshold")
    axes[0].set_ylabel("Score")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    axes[1].plot(fpr, tpr, color="#1f77b4", linewidth=2.5, label=f"ROC (AUC = {roc_auc:.3f})")
    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Classifier")
    axes[1].set_title("ROC Curve (Student Pass Test Set)")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_dir / "threshold_and_roc.png", dpi=150)
    plt.close(fig)


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    module_dir = out_dir.parents[1]
    plot_sigmoid_and_log_loss(out_dir)
    plot_threshold_and_roc(out_dir, module_dir)
    print(f"Saved visualizations to {out_dir}")


if __name__ == "__main__":
    main()
