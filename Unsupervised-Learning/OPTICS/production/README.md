# Local batch clustering

After [setup](../README.md#quick-start), run from OPTICS.

```powershell
python production/train.py
python production/predict.py
python -m pytest -q
python -m uvicorn api:app --app-dir production --host 127.0.0.1 --port 8000
```

[Training](train.py) saves the fitted preprocessing, transformed reference rows and OPTICS estimator together in production/models/optics-v1.joblib. Train before starting [the API](api.py). Load only trusted joblib artifacts. The version check occurs after deserialization.

In a second PowerShell window run

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$body = '[{"income_k":80,"spending_score":85}]'
Invoke-RestMethod http://127.0.0.1:8000/cluster -Method Post -ContentType application/json -Body $body
```

The example returned group 2 and reference ARI 1 in the saved environment. Each request must contain 1–100 rows. Supply exactly two finite numbers. Annual income in thousands must be between 0 and 100,000. Spending score must be between 1 and 100. Invalid requests return HTTP 422. Stop the local server with Ctrl+C.

## Batch contract

[Batch scoring](predict.py) refits on reference plus incoming rows using a fresh estimator. Labels refer only to this request. The reference is unchanged. Do not store the returned numbers as permanent customer identifiers.

Run `python examples/profile.py` to compare warm latency, resident memory and [stability](../outputs/profile.json). This example overwrites the local v1 bundle when training. Version data, preprocessing and estimator together for releases. Retain previous bundles for rollback. The demonstration has no authentication, rate limiting or durable monitoring. Keep it local.
