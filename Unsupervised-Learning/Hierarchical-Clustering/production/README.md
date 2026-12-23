# Local Ward segmentation API

After [setup](../README.md#quick-start), run from Hierarchical-Clustering.

```powershell
python production/train.py
python production/predict.py
python -m pytest -q
python -m uvicorn api:app --app-dir production --host 127.0.0.1 --port 8000
```

The [trainer](train.py) writes production/models/ward-v1.joblib. It includes fitted preprocessing, historical labels, Ward centers and baseline statistics. The [API](api.py) loads it once. [Inference](predict.py) uses a nearest-center approximation. The historical labels remain in the stored tree.

In another PowerShell window run

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$body = '[{"income_k":80,"spending_score":85}]'
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType application/json -Body $body
```

The example returns group 1 at standardized distance 0.273. Send 1–512 rows containing exactly two finite numbers. Income is in thousands of dollars between 0 and 100,000. Spending score must be between 1 and 100. Invalid batches return HTTP 422. Stop the server with Ctrl+C.

## Monitoring and release

Run `python examples/profile.py` after training to measure latency, memory and input shift. Read [the stability lesson](../theory/13_Production/README.md) and [tests](tests/test_hierarchy.py).

Only load trusted joblib artifacts. This teaching trainer overwrites the local v1 file. For independent releases, version the artifact and schema together, align group profiles and retain the prior artifact for rollback. Keep this unauthenticated example local.
