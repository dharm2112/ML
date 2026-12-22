# Local segmentation service

From K-Means after [setup](../README.md#quick-start) run

```powershell
python production/train.py
python production/predict.py
python -m pytest -q
python -m uvicorn api:app --app-dir production --host 127.0.0.1 --port 8000
```

[Training](train.py) uses [the shared feature pipeline](segments.py) and writes production/models/mall-v1.joblib locally. [Inference](predict.py) loads the trusted training artifact with its scaler and reference distribution. Train before starting [FastAPI](api.py). The model is loaded once at startup.

In another PowerShell window run

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$body = '[{"income_k":80,"spending_score":85}]'
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType application/json -Body $body
```

For this run the example maps to cluster 1 at standardized distance 0.273. Submit 1–512 objects. Each must contain exactly two finite numbers. Income is in thousands of dollars and must be between 0 and 100,000. Spending score must be between 1 and 100. Invalid batches return HTTP 422. Stop the local server with Ctrl+C.

## Monitor and release

Run `python examples/profile.py` to replay the reference population and a shifted batch. Check [distance and share drift](../theory/13_Production/README.md) and [latency measurements](../outputs/profile.json). The alert is a demonstration. Track windows over time and review sustained changes before refitting.

The trainer overwrites the local v1 bundle. For release, give each validated artifact a distinct version, align segment IDs and retain its environment for rollback. Joblib deserialization can execute code. Only load trusted files. The API is a local example with no authentication or persistent monitoring backend.
