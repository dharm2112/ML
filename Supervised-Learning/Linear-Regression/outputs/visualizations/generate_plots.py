"""Generate educational visualizations for Linear Regression."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression as SklearnLinearRegression

VIZ_DIR = Path(__file__).resolve().parent
BASE_DIR = VIZ_DIR.parents[1]
DATA_DIR = BASE_DIR / "datasets"
FROM_SCRATCH_PATH = BASE_DIR / "from-scratch" / "linear_regression.py"


def _load_from_scratch():
    spec = importlib.util.spec_from_file_location("from_scratch_lr", FROM_SCRATCH_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LinearRegression


def main() -> None:
    """Generate best-fit line, residual plot, and gradient descent loss curve."""
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    X_train = train_df[["study_hours"]]
    y_train = train_df["exam_score"]
    X_test = test_df[["study_hours"]]
    y_test = test_df["exam_score"]

    sk_model = SklearnLinearRegression()
    sk_model.fit(X_train, y_train)

    # 1. Best-fit line
    all_x = np.linspace(0.5, 9.5, 100).reshape(-1, 1)
    all_x_df = pd.DataFrame(all_x, columns=["study_hours"])
    line_y = sk_model.predict(all_x_df)

    plt.figure(figsize=(8, 5))
    plt.scatter(X_train["study_hours"], y_train, color="tab:blue", label="Train data")
    plt.scatter(X_test["study_hours"], y_test, color="tab:green", label="Test data")
    plt.plot(all_x, line_y, color="tab:red", linewidth=2, label="Fitted line")
    plt.title("Linear Regression: Best-Fit Line")
    plt.xlabel("Study Hours")
    plt.ylabel("Exam Score")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(VIZ_DIR / "best_fit_line.png", dpi=150)
    plt.close()

    # 2. Residual plot
    combined_X = pd.concat([X_train, X_test], ignore_index=True)
    combined_y = pd.concat([y_train, y_test], ignore_index=True)
    combined_preds = sk_model.predict(combined_X)
    residuals = combined_y.to_numpy() - combined_preds

    plt.figure(figsize=(8, 5))
    plt.scatter(combined_preds, residuals, color="tab:purple", s=60)
    plt.axhline(0.0, color="black", linestyle="--", linewidth=1.5)
    plt.title("Linear Regression: Residual Plot")
    plt.xlabel("Predicted Exam Score")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.ylim(-1.0, 1.0)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(VIZ_DIR / "residual_plot.png", dpi=150)
    plt.close()

    # 3. Gradient Descent cost curve
    FromScratchLR = _load_from_scratch()
    gd_model = FromScratchLR(learning_rate=0.01, epochs=1000)
    gd_model.fit(train_df["study_hours"], y_train)

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(gd_model.loss_history_) + 1), gd_model.loss_history_, color="tab:orange")
    plt.title("Gradient Descent Convergence (MSE vs Epochs)")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error (MSE)")
    plt.yscale("log")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(VIZ_DIR / "gradient_descent_loss.png", dpi=150)
    plt.close()

    print("Saved visualizations to", VIZ_DIR)


if __name__ == "__main__":
    main()
