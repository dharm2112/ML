# Local batch inference

Use the [module setup](../README.md#quick-start). From AdaBoost run

```powershell
python production/train.py
python production/predict.py
'[{"income":4800,"debt":1200,"history_years":4}]' | python production/predict.py --stdin
python -m pytest -q
```

[Training](train.py) uses three-fold ROC-AUC search on 450 simulated cases and reports results for 150 held-out rows. The ignored models/loan.joblib stores the fitted pipeline, training means and scikit-learn version. Load only trusted local artifacts. Retrain when dependencies change. The version check runs after deserialization and cannot protect against untrusted files.

[Prediction](predict.py) accepts a JSON array of 1–512 objects with exactly three numeric fields. Income must be at least 1. Debt and history must be nonnegative. All fields must be finite and at most one billion. Invalid records fail the entire batch. Output 1 indicates a simulated approval, 0 a simulated rejection.

The [pipeline](loan.py) logs batch size and elapsed milliseconds. At 30 or more records it also logs positive share and shifts from training means. Reuse the loaded bundle across batches to avoid repeated disk access. Track latency percentiles, rejection counts and delayed-label recall by data version. Keep the prior validated bundle and its environment available for rollback.

This local exercise uses invented labels. It has no authorization layer or live monitoring service. NumPy 2.5 can issue joblib array-shape deprecation warnings during reload. The [tests](tests/test_ada.py) check that predictions survive the round trip.
