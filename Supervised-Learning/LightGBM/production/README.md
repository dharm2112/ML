# Local churn service

Follow the [quick start](../README.md#quick-start). Run these commands from LightGBM.

```powershell
python production/churn.py
python production/predict.py
python -m pytest -q
python -m uvicorn api:app --app-dir production --host 127.0.0.1 --port 8000
```

[Training](churn.py) selects an iteration count on a stratified 225/75 split, refits on 300 records and evaluates 100 untouched records. It saves native trees and metadata in the ignored production/models/churn-v1 folder. Train before launching the server. The [application](api.py) loads the bundle once at startup.

## Send a request

In another PowerShell window run

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$body = '[{"tenure_months":8,"monthly_charge":77,"support_calls":4,"contract":"monthly"}]'
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType application/json -Body $body
```

Expect a probability near 0.8001. Submit 1–256 rows. All four keys are required and allow explicit null. Contract accepts monthly, annual or two_year. Numeric inputs must be finite and nonnegative. Caps are 1,200 months, one million charge units and 100,000 whole calls. The API rejects malformed batches with HTTP 422. See [tests](tests/test_light.py).

## Docker

Stop the local server before using the same port. Start Docker Engine and run from the module root.

```powershell
docker build -f production/Dockerfile -t lightgbm-churn:local .
docker run --rm -p 127.0.0.1:8000:8000 lightgbm-churn:local
```

The [image](Dockerfile) trains on the bundled data during build. For controlled releases promote a validated model with pinned dependencies and preserve the previous image for rollback.

## Monitor

The application logs row count and prediction latency. For batches of at least 30 it also records changes in monthly-contract share, missing-cell share and mean score relative to training prevalence. Aggregate over meaningful windows. Review p95 latency, failures, input drift and delayed-label log loss by cohort. An input shift alone cannot prove a drop in quality.

This teaching service has no authentication, rate limiting or persistent monitoring backend. Keep it local.
