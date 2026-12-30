# Local GMM service

Use the [module environment](../README.md). Run these commands from the GMM directory.

1. Check [config.json](config.json). The demo uses three components, full covariance, five starts and seed 42.
2. Run `python production/train.py`. It saves the [pipeline](segments.py) under production/models/gmm-v1.joblib, reloads it, verifies probabilities and prints median and 95th percentile latency over 100 warmed single-row calls. This excludes HTTP overhead.
3. Run `python production/monitor.py` for [simulated drift](../outputs/drift.json). The [baseline](../outputs/baseline.json) describes a separate train and holdout split.
4. Run `python -m pytest production/tests -q` to check the math, covariance diagnostics and API.
5. Start `python -m uvicorn api:app --app-dir production`. In another PowerShell window send a profile with the same observation window and spending units.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$body = @{days_since=10; orders=5; total=150.00} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/cluster -Method Post -ContentType application/json -Body $body
```

Expect a version, winning index, posterior vector and log density in standardized coordinates. The API requires complete profiles with positive orders and nonnegative recency and spend. Invalid inputs return 422. A missing model returns 503. Stop with Ctrl+C.

Load trusted artifacts only. This unauthenticated demo is for localhost. Training overwrites the local model and the API caches its first load. Restart after retraining. For deployment, version feature definitions and artifacts, check [drift and covariance diagnostics](../theory/13_Production_ML/README.md), and retain a rollback version.
