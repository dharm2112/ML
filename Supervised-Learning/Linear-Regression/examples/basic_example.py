"""Basic runnable example using the from-scratch Linear Regression model."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
FROM_SCRATCH_PATH = BASE_DIR / "from-scratch" / "linear_regression.py"
DATA_DIR = BASE_DIR / "datasets"

spec = importlib.util.spec_from_file_location("from_scratch_lr", FROM_SCRATCH_PATH)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
LinearRegression = module.LinearRegression


def main() -> None:
    """Train on train.csv and evaluate on test.csv using from-scratch code."""
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    model = LinearRegression(learning_rate=0.01, epochs=10000)
    model.fit(train_df["study_hours"], train_df["exam_score"])

    predictions = model.predict(test_df["study_hours"])

    print(f"Learned equation: y = {model.intercept:.4f} + {model.slope:.4f} * x")
    for hours, actual, pred in zip(
        test_df["study_hours"], test_df["exam_score"], predictions
    ):
        print(f"study_hours={hours} | actual={actual:.2f} | predicted={pred:.4f}")


if __name__ == "__main__":
    main()
