"""Explore how changing the classification threshold affects TP/FP/TN/FN, Precision, and Recall."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    module_dir = Path(__file__).resolve().parents[1]
    train_df = pd.read_csv(module_dir / "datasets" / "train.csv")
    test_df = pd.read_csv(module_dir / "datasets" / "test.csv")

    feature_cols = [c for c in train_df.columns if c != "passed"]
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
    ])
    model.fit(train_df[feature_cols], train_df["passed"])
    y_true = test_df["passed"].to_numpy()
    y_prob = model.predict_proba(test_df[feature_cols])[:, 1]

    print(
        f"{'Threshold':>9} | {'TP':>3} {'FP':>3} {'TN':>3} {'FN':>3} | "
        f"{'Precision':>9} {'Recall':>8} {'F1':>8}"
    )
    print("-" * 64)
    for thr in np.arange(0.20, 0.85, 0.10):
        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        print(
            f"{thr:>9.2f} | {tp:>3} {fp:>3} {tn:>3} {fn:>3} | "
            f"{prec:>9.4f} {rec:>8.4f} {f1:>8.4f}"
        )


if __name__ == "__main__":
    main()
