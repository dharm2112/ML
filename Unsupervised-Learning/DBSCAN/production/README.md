# Local customer assignment service

Complete the [quick start](../README.md#quick-start). Run from DBSCAN.

```powershell
python production/train.py
python production/predict.py
python -m pytest -q
python -m uvicorn api:app --app-dir production --host 127.0.0.1 --port 8000
```

[Training](train.py) saves the historical labels in [mall.json](../outputs/mall.json) and a local production/models/dbscan-v1.joblib bundle. The [API](api.py) loads it once at startup. Use only trusted joblib files. The version check occurs after deserialization.

In a second PowerShell window run

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$body = '[{"income_k":80,"spending_score":85}]'
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType application/json -Body $body
```

The reference run returns group 4 and nearest distance 0.0865. Requests accept 1–512 rows with exactly two finite numbers. Annual income in thousands must be between 0 and 100,000. Spending score must be between 1 and 100. Invalid batches receive HTTP 422. Stop the server with Ctrl+C.

## Inference contract

[Assignment](predict.py) applies the saved transformation and computes distances against reference cores in blocks of 64 rows. If no core is within ε, return −1. Multiple matching groups set ambiguous to true. Exact ties use the first saved core. A bundle with no cores returns −1 and null distance for every row. The service never updates density using incoming requests.

Read [monitoring and refitting](../theory/12_Production/README.md) and run `python examples/profile.py` to reproduce the drift experiment. The demo overwrites the local v1 bundle. For release, version the schema and artifact together, validate common rows and preserve the previous artifact for rollback. Keep this unauthenticated example local.
