# Production-Oriented KNN Pipeline

This local Iris example demonstrates a reusable **median imputation → StandardScaler → KNeighborsClassifier** pipeline with training-only GridSearchCV, input validation, Joblib persistence and held-out evaluation. The reusable builder also supports regression, exercised by the housing project and tests.

## Commands

From `Supervised-Learning/KNN/production`:

```bash
python -m pip install -r requirements.txt
python -m src.train
python -m src.evaluate
python -m src.predict
python -m pytest -q
```

Run tests from this `production` directory so its local `src` package and pytest configuration are used. The repository's algorithm modules are separate local projects; a single root-level pytest invocation does not configure all of their imports.

Training persists `../outputs/knn_iris.joblib` (Git-ignored). Evaluation writes `metrics.json` and `expected_predictions.csv` beside it. Inference loads the saved pipeline and reports batch prediction time in milliseconds, excluding artifact loading and input validation. This is a single local measurement, not a throughput or p95 benchmark. Measure repeated warmed requests under representative load for service capacity planning.

## Modules and Data Flow

| Module | Responsibility |
| :--- | :--- |
| `config.py` | Seed, feature names, working-directory-independent paths |
| `data_loader.py` | Deterministic stratified split and strict named input validation |
| `preprocessing.py` | Reusable classifier/regressor pipelines |
| `train.py` | Five-fold macro-F1 search on training rows; refit and persist |
| `evaluate.py` | Test accuracy, macro precision/recall/F1, confusion matrix and predictions |
| `predict.py` | Trusted artifact loading, validated inference and timing |
| `tests/` | Scratch/library parity, edge cases, schema, preprocessing and persistence checks |

The model bundle includes feature order, seed, selected parameters, CV score and sklearn version. Dependencies specify minimum compatible versions; capture an exact environment for deployment and load with matching versions. Artifact deserialization is **only for trusted files** because Joblib can execute Python code.

## Input Contract

Provide a nonempty numeric pandas DataFrame containing exactly the four features in `config.py`. Columns may arrive in any order; they are reordered to the saved schema. Missing/extra/duplicate columns, numeric strings, booleans, infinity and entirely missing rows are rejected. Individual NaN cells are imputed using fitted training medians. Unseen finite values are accepted; this is schema validation, not an out-of-distribution detector.

```python
import pandas as pd
from src.predict import predict

rows = pd.DataFrame([{
    "sepal_length": 5.1, "sepal_width": 3.5,
    "petal_length": 1.4, "petal_width": 0.2,
}])
labels, batch_ms = predict(rows)
print(labels, batch_ms)
```

## Limitations and Operational Checks

This is a local teaching workflow, not an HTTP service or deployment system. Production training uses fixed bundled Iris data; custom data requires an explicit target schema, missing-column policy and appropriate split strategy. A saved KNN model retains training examples, so artifacts need appropriate data access controls. Model size and inference cost grow with training data. Monitor feature distributions, neighbor distances, missingness, per-class errors and latency; retrain through an evaluated versioned workflow when needed. Class imbalance, noisy features and distant queries can make a confident-looking vote unreliable. No automatic drift monitoring, calibration, abstention, authentication or model registry is implemented here.
