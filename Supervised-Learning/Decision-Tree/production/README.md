# Production-Oriented Decision Tree Workflow

This local synthetic loan project demonstrates **schema validation → imputation/encoding → training-only CV → held-out evaluation → persistence → prediction/explanation → batch monitoring**. It follows the repository's modular `src` structure. It is not a deployed lending system.

## Run the Workflow

From `Supervised-Learning/Decision-Tree/production`:

```bash
python -m pip install -r requirements.txt
python -m src.train
python -m src.evaluate
python -m src.predict
python -m src.monitor
python -m pytest -q
```

CSV fixtures are included. Training writes `../outputs/loan_tree.joblib` (Git-ignored). Evaluation writes `metrics.json` and `expected_predictions.csv`. Monitoring writes `monitoring.json`. Tests use temporary artifacts and do not overwrite the saved demonstration model. Run tests from this directory so the local `src` package resolves; the repository's independent modules are not configured as one root-level test package.

## Modules

| File | Responsibility |
| :--- | :--- |
| `config.py` | Paths, seed and loan/churn schemas |
| `data_loader.py` | CSV loading and named/type-checked input validation |
| `preprocessing.py` | Numeric median imputer, categorical sentinel/one-hot encoder, tree |
| `train.py` | Four-fold stratified grid search over depth, leaf size and pruning alpha |
| `evaluate.py` | Held-out accuracy, macro precision/recall/F1, confusion matrix, ROC-AUC, log loss |
| `predict.py` | Saved-model prediction, timing and exact decision paths |
| `monitor.py` | Training reference summaries and batch drift/performance reports |
| `tests/` | Scratch arithmetic/parity, validation, persistence, monitoring and explanation tests |

All imputers and encoders live inside the pipeline supplied to GridSearchCV. They are fitted separately in each training fold, then refitted on the entire training partition with the chosen tree. The test CSV is used only afterward. No scaler is needed for the threshold-based estimator. The saved bundle contains schema, class order, selected parameters, CV score, random seed, sklearn version and training reference summaries.

## Input Contract and Inference

Provide a nonempty pandas DataFrame with **exactly** `income`, `debt_ratio`, `credit_score`, `employment`. Column order may differ; validation restores the saved order. Numeric fields must have numeric dtypes; numeric strings and booleans are rejected. Categorical values must be nonempty strings or missing. Extra/missing/duplicate columns, infinity and entirely missing rows fail early.

Individual missing numeric cells use training medians; categorical missingness becomes `__missing__`. Unknown category strings are accepted and one-hot encoded as an all-zero block. Unknown values are tracked by the monitor. Validation does not prove that a finite numeric value is realistic; application-specific ranges and business rules would need separate design and validation.

```python
import pandas as pd
from src.predict import predict

rows = pd.DataFrame([{
    "income": 65000., "debt_ratio": 0.25,
    "credit_score": 710., "employment": "salaried",
}])
labels, batch_ms = predict(rows)
print(labels, batch_ms)
```

The printed latency measures the pipeline prediction call only, excluding artifact loading, validation and explanation. It is a single batch timing, not p95/p99 service latency. Measure repeated representative workloads before planning capacity.

## Explain a Prediction

`explain(frame, bundle)` applies the fitted preprocessing, casts to the estimator's float32 representation, and follows each split. It returns transformed feature names, compared values, operators, thresholds and leaf IDs. Tests compare those IDs with sklearn `apply`, including a value just above a threshold that rounds down in float32. These are model rules, not causal explanations or approval justifications. One-hot conditions must be translated back to categories for a user-facing interface.

## Monitor Drift and Performance

`python -m src.monitor` compares the test batch with reference statistics saved from training and records:

- Absolute numeric mean shift divided by training standard deviation; flag above **1.0**. A fully missing batch column or an undefined shift also requests review.
- Unseen category fraction among all batch rows; flag above **5%**.
- Absolute missing-rate change; flag above **10 percentage points**.
- Labeled-batch classification metrics; ROC-AUC is null when a batch has only one class.

These thresholds are illustrative and are not statistically calibrated alarms. The tests create deliberate shifts and check that alerts fire. The script runs once when invoked; it does not schedule monitoring or send notifications. Mean shifts miss changes in variance, distribution shape and feature relationships. Performance monitoring needs delayed ground truth, representative batches, time/subgroup analysis and an agreed baseline. A drift alert does not by itself establish performance loss or authorize automatic retraining.

## Artifacts and Limitations

Only load **trusted** Joblib files: deserialization can execute code. Minimum dependency versions are listed for learning convenience; freeze exact versions and verify compatibility before deployment. Training uses the fixed synthetic loan schema and binary labels 0/1; the metric helper assumes that probability columns follow that order. Adapt both schema and evaluation if using different labels/tasks.

The workflow does not provide an API server, authentication, model registry, alert delivery, calibration or fairness validation. Synthetic loan/churn formulas are not real decision policies. Trees can overfit, shift under small data changes and output overconfident probabilities. Keep generated artifacts and feature summaries under appropriate access controls when substituting real data.
