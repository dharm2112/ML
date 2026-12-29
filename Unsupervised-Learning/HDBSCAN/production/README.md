# Local customer segmentation runbook

Follow the [module setup](../README.md) first. Run all commands from the HDBSCAN directory.

1. Inspect [config.json](config.json) and [feature definitions](segments.py). Keep prediction_data enabled.
2. Run `python production/train.py` to create the local models/hdbscan-v1.joblib under production. It contains the fitted median imputer, robust scaler and model. Training prints elapsed seconds and the change in resident memory.
3. Run `python production/monitor.py` to compare an unchanged batch with simulated inactivity. Inspect [membership counts and noise](../outputs/monitor.json).
4. Run `python -m pytest production/tests -q`. API tests use a temporary artifact.
5. Run `python -m uvicorn api:app --app-dir production`. In another PowerShell window try the following requests.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$body = @{days_since=12; orders=8; total=430.50} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/cluster -Method Post -ContentType application/json -Body $body
```

The response includes the model version, segment and strength. Segment −1 means unassigned. Negative inputs and zero orders fail validation. A missing artifact returns 503. Stop with Ctrl+C.

Only load trusted joblib artifacts. This educational service has no authentication. Keep it on localhost. Re-training overwrites the demo file. Restart the process to refresh the cached pipeline. For deployment, publish a new immutable version, review group overlap and drift, then switch traffic with rollback available. See [production considerations](../theory/12_Production_ML/README.md).
