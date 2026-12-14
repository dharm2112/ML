# Local spam classifier

Run from this directory after installing [requirements](requirements.txt).

```powershell
python -m src.train
python -m src.predict
python -m src.evaluate
python -m pytest -q
python -m src.api
```

The final command starts a loopback server. In a second PowerShell window run

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType application/json -Body '{"texts":["claim a cash prize","team meeting","zzunknown"]}' | ConvertTo-Json -Depth 5
```

Stop the server with Ctrl+C. Each result gives the label, spam probability and a flag for an empty vocabulary match. The API accepts 1–1000 nonblank strings up to 10,000 characters each and a total body of 65,536 bytes. Invalid JSON or messages return 400, invalid body sizes 413 and unknown POST routes 404.

## How the pieces fit

1. [Configuration](src/config.py) defines the paths, seed, version and search grid. [Data loading](src/data_loader.py) validates the local corpus and splits it.
2. [Training](src/train.py) refits the [pipeline](src/preprocessing.py) in each training fold. It writes `models/spam-mnb-v1.joblib` locally and [metadata](models/spam-mnb-v1.json) with the corpus hash and selected parameters. Only load trusted artifacts in a compatible environment.
3. [Prediction](src/predict.py) reuses the fitted vocabulary. [Evaluation](src/evaluate.py) exports scores without message bodies. Call `monitor(texts, bundle)` for unlabeled batches or pass labels for quality metrics.
4. [The API](src/api.py) loads the bundle once. [Tests](tests/test_pipeline.py) verify validation, serialization, vocabulary isolation, unknown words and HTTP responses. The HTTP test needs local socket access.

Track latency, vocabulary coverage, predicted spam fraction and delayed-label errors. Keep historical baselines for comparison. For a new release change VERSION before retraining and retain the previous bundle and its matching code. Repeating training with the same version replaces that local artifact.

This single-process teaching server is for local use. A public service would need authentication, transport security, resource controls and an appropriate serving stack.
