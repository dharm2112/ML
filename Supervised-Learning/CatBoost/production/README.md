# Local churn prediction

Complete the [quick start](../README.md#quick-start). From the CatBoost directory run

```powershell
python production/churn.py
python production/predict.py
python -m pytest -q
python -m uvicorn api:app --app-dir production --host 127.0.0.1 --port 8000
```

[Training](churn.py) selects iterations on a 225/75 split, refits on 300 rows and evaluates 100 held-out records. It writes trees.cbm and metadata.json inside the ignored production/models/cat-churn-v1 folder. Train before starting [FastAPI](api.py). [Batch inference](predict.py) loads the same artifact.

In a second PowerShell window run

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$body = '[{"tenure_months":8,"monthly_charge":77,"support_calls":4,"contract":"monthly"}]'
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType application/json -Body $body
```

The saved example scored about 0.723. Stop the server with Ctrl+C. Send 1–256 records. Each must contain exactly the four keys above. Explicit nulls are accepted. Contract allows monthly, annual or two_year. Numeric inputs must be finite and nonnegative. Upper limits are 1,200 months, 1,000,000 monthly charge units and 100,000 whole calls. Invalid batches receive HTTP 422. See [API tests](tests/test_catboost_module.py).

## Operations

The model loads once at startup. The service logs batch size and scoring latency. Batches of 30 or more also report changes in missingness, monthly-contract share and average score relative to training prevalence. Compare trends across windows and review delayed outcomes before retraining.

The example trainer overwrites its local bundle. For a release, assign a new version, keep metadata and trees together, check reload parity and retain the previous bundle for rollback. This local service has no authentication, traffic limits or durable monitoring system. The data are synthetic.
