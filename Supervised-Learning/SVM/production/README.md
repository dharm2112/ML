# Local SVM training and inference

Run in `Supervised-Learning/SVM/production`.

```bash
python -m pip install -r requirements.txt
python -m src.train
python -m src.evaluate
python -m src.predict
python -m pytest -q
```

[Configuration](src/config.py) holds the version, seed, paths and search grid. [Loading](src/data_loader.py) recodes malignant to 1, splits the bundled data and validates measurements. [Preprocessing](src/preprocessing.py) keeps median imputation and standardization inside every training fold. [Training](src/train.py) selects the balanced SVC by four-fold ROC-AUC and fits three sigmoid-calibrated pipeline copies. Calibration uses the selected settings. Selection has seen all training labels, so use the untouched test partition for final quality estimates.

[Utilities](src/utils.py) log to console and logs/workflow.log, serialize JSON metadata and reject unknown artifact versions. The full Joblib bundle lives under models/ and is ignored by Git. Train before inference and load only trusted artifacts. Increment VERSION before retaining another model. Running the same version overwrites its files. The [metadata](models/svc-wisconsin-v1.json) includes the exact schema, seed, training reference statistics and scikit-learn version.

## Prediction contract

```python
from src.data_loader import load_split
from src.predict import predict
from src.utils import load_model

bundle = load_model()
batch = load_split()[1].head()
labels, probabilities = predict(batch, bundle)
```

Use all 30 named numeric fields. The validator restores column order. Missing cells use training medians. Duplicate, extra or absent columns, nonnumeric types, infinity and entirely missing rows raise ValueError. Missing artifacts raise FileNotFoundError with the training command. The example threshold is above 0.5 for class 1. [Prediction](src/predict.py) warms up once and times validation and inference together, excluding model loading. Reuse the loaded bundle across batches.

## Monitoring and API exercise

[Evaluation](src/evaluate.py) exports metrics and row predictions. Call `monitor(frame, bundle)` for missing rates, positive prediction rate and mean shifts measured in training standard deviations. Review shifts above one or undefined values. This teaching threshold misses changes in distribution shape. Supply aligned labels to measure precision, recall, F1, confusion matrix, ROC-AUC and average precision. Single-class batches return null for ranking metrics.

For an API, load the trusted bundle at startup, accept a bounded JSON list of measurement records on POST /predict, validate a DataFrame and return version, labels and scores. Map invalid inputs to 422 and missing service artifacts to 503. Log counts and latency without raw measurement records. Test schema failures, timeouts and version rollback before serving. This module runs locally and includes no deployed endpoint or scheduled monitoring.
