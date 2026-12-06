"""Custom prediction example using the production model bundle."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
PRODUCTION_DIR = BASE_DIR / "production"
if str(PRODUCTION_DIR) not in sys.path:
    sys.path.insert(0, str(PRODUCTION_DIR))

from src.config import DEFAULT_CONFIG
from src.predict import predict_from_dataframe
from src.train import train_model


def main() -> None:
    """Ensure model is trained, then predict on custom student study hours."""
    if not DEFAULT_CONFIG.model_path.exists():
        train_model()

    custom_data = pd.DataFrame({"study_hours": [1.5, 4.25, 6.5, 10.0]})
    predictions = predict_from_dataframe(custom_data)

    for hours, score in zip(custom_data["study_hours"], predictions):
        print(f"study_hours={hours} -> predicted_exam_score={score:.2f}")


if __name__ == "__main__":
    main()
