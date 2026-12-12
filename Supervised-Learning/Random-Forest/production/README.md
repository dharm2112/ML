# Production-Oriented Random Forest Workflow

The end-to-end project is a **synthetic loan classifier** with named schema validation, fold-local preprocessing/tuning, versioned persistence, held-out evaluation, load-once inference, exact small-feature SHAP explanations and batch monitoring. It is a local teaching workflow, not a deployed lending service.

## Commands

From `Supervised-Learning/Random-Forest/production`:

```bash
python -m pip install -r requirements.txt
python -m src.train
python -m src.evaluate
python -m src.predict
python -m src.monitor
python -m src.explain
python -m pytest -q
```

Training creates `../outputs/rf-loan-v1.joblib` (Git-ignored) and a tracked JSON metadata record. Evaluation writes test metrics and 100 test-row predictions. Monitoring and SHAP write separate JSON reports. Run tests here so the local `src` package and pytest configuration resolve. Test artifacts go into temporary directories, not the demonstration model path.

## Module Responsibilities

| Module | Responsibility |
| :--- | :--- |
| `config.py` | Paths, model/schema versions, random seed, eight CSV schemas |
| `data_loader.py` | Load splits, validate named types/features/targets |
| `preprocessing.py` | Median numeric imputation, categorical missing sentinel and one-hot encoder, forest |
| `train.py` | Stratified CV search, full refit, model bundle and provenance metadata |
| `evaluate.py` | Held-out binary metrics and prediction export |
| `predict.py` | Trusted model loading, schema-version check, reusable batch prediction and timing |
| `monitor.py` | Reference summaries, drift heuristics and labeled-batch metrics |
| `explain.py` | Exact interventional empirical-background SHAP for small raw schemas |

Preprocessing is inside the pipeline passed to GridSearchCV. Every fold fits its own imputer/encoder; the selected pipeline refits on all training rows. Test labels do not participate in tuning. Forest-level OOB is deliberately not used as the production selection metric because globally fitted preprocessing is not independent of rows later treated as OOB by individual trees.

## Input Contract

Supply exactly `income`, `debt_ratio`, `credit_score` and `employment` as a nonempty pandas DataFrame. Column order may vary; validation restores saved order. Numeric strings, booleans in numeric fields, infinity, non-string category values, blank category strings, duplicate/missing/extra columns and entirely missing rows are rejected.

Individual numeric NaNs are imputed with training medians. Categorical missingness uses `__missing__`; unseen category strings receive an all-zero one-hot block and are counted by monitoring. These are explicit fallback rules, not evidence that the model understands unseen categories. Finite out-of-range values pass type/schema checks; realistic application-specific range rules are not implemented.

```python
import pandas as pd
from src.predict import load_model, predict

bundle = load_model()  # Load once, reuse for subsequent batches.
rows = pd.DataFrame([{
    "income": 65000., "debt_ratio": 0.25,
    "credit_score": 710., "employment": "salaried",
}])
labels = predict(rows, bundle)
```

The command-line demo warms the model and times a 100-row batch including validation and preprocessing, but excluding artifact loading. It is a single measurement, not p95/p99 throughput benchmarking. Compare batch sizes, tree counts, depths and worker counts on representative hardware. Avoid repeatedly deserializing the model or nesting unrestricted parallelism.

## Versioning and Artifact Safety

The bundle and metadata include `model_version`, `schema_version`, feature schema, selected parameters, training CV metric, seed, Python/library versions and SHA-256 of the training CSV. Preprocessing is saved with the estimator. `load_model` rejects unsupported schema versions. Re-running training overwrites the same named demonstration version; increment the version or supply a new path to retain distinct candidates. This is metadata/file versioning, not a complete registry or deployment promotion system.

Only deserialize **trusted** Joblib files: loading them can execute Python code. The bundle includes a small training background for SHAP as well as numeric/category reference summaries; real-data replacements would require appropriate artifact access controls. Requirements specify minimum versions, not an exact deployment lockfile. Match the recorded environment when reproducing saved models.

## SHAP Explanations

`exact_shap(frame,bundle)` explains class-1 probability for binary labels [0,1]. For every query it evaluates all coalitions of raw features against 12 saved training background rows, then applies the factorial Shapley weights. It returns baseline probability, model probability, named feature contributions and additivity error. Tests check a known additive model and the fitted forest.

This is exact for the specified **interventional empirical-background game**, using no optional `shap` dependency. It is not the optimized Tree SHAP implementation. It has exponential cost, so input is limited to eight features and ten query rows; the default loan example has four features. Background choice affects results. Replacing features can create unrealistic combinations when inputs are correlated, and contributions are not causal effects. For larger systems, evaluate an optimized explainer with explicitly chosen background/dependence/output settings. Raw category columns remain grouped rather than explaining individual one-hot bits separately.

## Monitoring

`python -m src.monitor` compares a batch with training reference summaries and reports:

- Numeric mean shift in training standard-deviation units; review above 1.0 or when undefined.
- Fraction of unseen categorical values; review above 5%.
- Change in missing-value rate; review if the absolute change exceeds 10 percentage points.
- Labeled-batch accuracy, macro precision/recall/F1, confusion matrix, ROC-AUC and log loss. AUC is null for a one-class batch.

Thresholds are illustrative, not statistically calibrated. Mean-only checks miss variance, shape, relationship and concept drift. The tests deliberately inject shifts to verify alert behavior. The script runs on demand and does not schedule itself, notify anyone or retrain models. Real monitoring needs ground-truth arrival handling, suitable time/subgroup baselines and reviewed response procedures.

## Limitations

This is a synthetic local workflow with a fixed binary production target. Other project schemas/regression are supported by the reusable builder and project script, but the production evaluator/explainer assume loan classes [0,1]. There is no API service, authentication, registry, automatic rollback, calibration or real-world financial validation. Trees can still overfit or shift under changed data. Keep the separate test partition and validate the whole pipeline for any actual application.
