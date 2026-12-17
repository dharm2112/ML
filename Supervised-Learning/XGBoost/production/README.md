# 24 · Run the local churn service

This example demonstrates a repeatable training and serving workflow. Use Python 3.12 and the [root setup](../README.md). From the XGBoost directory, in a terminal using the module environment, run

```powershell
Set-Location production
python -m src.train
python -m src.evaluate
python -m src.predict
python -m pytest -q
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In a second PowerShell window run

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$body = '{"rows":[{"tenure_months":12,"monthly_charge":79.0,"support_calls":2,"contract":"monthly"}]}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType application/json -Body $body
```

Stop with Ctrl+C. The FastAPI schema is visible at /docs. Batch mode accepts `python -m src.predict --input customers.csv` with only the four raw columns. The default uses the test features. It overwrites [batch.csv](../outputs/batch.csv) with predictions in input order.

## From source to score

- [Config](src/config.py) sets seed, paths, release ID, schema and search grid. [Data loading](src/data_loader.py) rejects invalid labels, empty observations, out-of-range numbers and unknown contracts. Monthly, annual and two-year contracts use the values monthly, annual and two_year.
- [Feature engineering](src/feature_engineering.py) computes calls divided by tenure plus one. Two calls in twelve completed months gives 2/13. [Preprocessing](src/preprocessing.py) enforces column order and fixed categories. Individual missing values are supported.
- [Training](src/train.py) selects by stratified CV log loss. A timestamped experiment records candidate results. [Evaluation](src/evaluate.py) measures probabilities and labels. [Utilities](src/utils.py) record SHA-256 hashes and JSON events.
- [The manifest](models/churn-xgb-v1/manifest.json) pairs [JSON](models/churn-xgb-v1/model.json) and [UBJSON](models/churn-xgb-v1/model.ubj) with schema, version, metrics and reference data. These files contain the estimator. Preserve the preprocessing code alongside them. [Inference](src/predict.py) verifies hashes and compatibility before loading. Use trusted artifact storage because hashes alone do not authenticate a manifest.
- [FastAPI](api/main.py) loads once at startup. [Schemas](api/schemas.py) accept 1–500 records, exactly four required fields, nonnegative integer months and calls, finite charges, and nullable individual fields. Invalid requests return 422. Model failures return a generic 500. [Integration tests](tests/test_pipeline.py) compare response scores with batch output and both saved formats.

## Operation and retraining

Logs in logs/events.log contain timing and aggregate deltas. Review missingness, monthly contract share, positive rate and mean score over sufficiently large windows. A shift in inputs calls for investigation. Compare delayed-label log loss, precision, recall and calibration by cohort to detect changes in performance. Track p50 and p95 latency at several batch sizes, including request parsing and queueing. Prefer repeatable measurements on serving hardware before moving inference to CUDA.

Change VERSION before retraining to retain the previous bundle. Running the same version replaces its files. Use a fresh chronological holdout and an explicit release criterion. Store the model, source revision and environment together. Switch releases only after reload, schema and prediction parity checks. Roll back by restoring the last validated release and restarting the process. See [checkpoint continuation](../theory/22_Native_API/README.md) for adding rounds to a prior model.

The supplied service binds locally. Before exposing it externally, add authenticated transport, access control, request-size and rate limits, durable monitoring and release automation. The small synthetic dataset cannot validate real retention decisions.

## Practice

Replay a null contract, an unknown label and a duplicate batch. Verify response order, 422 behavior and aggregate logging. Compare cold startup with ten warm calls.

[Course guide](../README.md) · [Next lesson](../theory/interview.md)
