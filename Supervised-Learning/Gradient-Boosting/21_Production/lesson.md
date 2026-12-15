# 21 · Operate the churn pipeline locally

The learning scripts print intermediate arrays. The service uses an explicit input schema, a versioned pipeline and a single prediction function for CLI and HTTP.

## Train and run

From the Gradient-Boosting folder run the following in PowerShell.

```powershell
Set-Location 21_Production
python -m churn.train
python -m churn.predict
python -m churn.api
```

Training writes a local joblib file and [metadata](models/churn-gb-v1.json). The last command listens at 127.0.0.1 port 8000. In another PowerShell window run

```powershell
$body = '[{"tenure_months":8,"monthly_charge":75,"support_calls":4,"contract":"monthly"}]'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -Body $body -ContentType application/json
```

The example gives about 0.79 probability and label 1 on the tested build. Stop with Ctrl+C. Run `python -m pytest -q` from the Gradient-Boosting root. The [integration tests](tests/test_service.py) send HTTP bytes through the actual request handler in memory.

## Follow a record

1. [Configuration](churn/config.py) names the feature order, model version, seed and search space. [Ingestion](churn/data.py) checks targets and validates records. Submit 1–500 rows with exactly the four fields above. Counts must be nonnegative whole numbers. Charges must be nonnegative. Contracts may be monthly, annual or two_year. Individual missing fields use JSON null. Entirely empty rows are rejected.
2. [Preprocessing](churn/pipeline.py) computes calls per month, imputes numbers and contracts and encodes categories. A row with 4 calls in 8 months yields 4/9. The denominator protects new customers at zero tenure.
3. [Training](churn/train.py) performs stratified search and records data hash, package version, parameters, held-out metrics and permutation effects. [Evaluation](churn/metrics.py) saves JSON with rows ordered by actual class.
4. [Loading and inference](churn/predict.py) check the stored version and scikit-learn release. Only deserialize trusted files. Loading a malicious joblib file can execute code before metadata checks. Reusing a version overwrites its artifact. Change VERSION for a new release and retain the previous environment for rollback.
5. [The server](churn/api.py) loads once, validates every batch and logs timing and row count. Malformed inputs return 400, missing or invalid request sizes outside 1–131072 bytes return 413, and unknown POST routes return 404.

## Monitoring

Compare monthly-contract share and missing-cell rate against training levels over meaningful windows. Mean probability minus training prevalence can signal a change in customer mix or calibration. It cannot establish concept drift without outcomes. Once labels arrive, compare log loss and class recall by cohort. Track p50 and p95 latency, errors and rows per second. Batch timing excludes network transport.

The single-process server is a loopback exercise. Before external deployment add authentication, encrypted transport, access controls, resource limits, independent monitoring and a rollback procedure.

## Practice

Try a row with a null contract, then a negative support count. Verify the response status and ensure logs do not include raw customer records. Simulate rising missingness across several batches and inspect the reported deltas.

[Module guide](../README.md) · [Next lesson](../22_Interview_Questions/lesson.md)
