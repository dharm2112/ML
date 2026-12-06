# Production-Oriented Linear Regression

This module demonstrates how to structure a Machine Learning project with modular Python code, centralized configuration, logging, input validation, model serialization, and automated `pytest` tests.

## Architecture

| File | Responsibility |
| :--- | :--- |
| `src/config.py` | Centralized paths, feature/target schema, random seed, and logging setup |
| `src/data_loader.py` | CSV loading and schema presence checks |
| `src/preprocessing.py` | Feature ordering, numeric casting, and NaN/Inf validation |
| `src/train.py` | Trains `LinearRegression` and serializes the model bundle via `joblib` |
| `src/evaluate.py` | Evaluates on `test.csv` and writes `outputs/metrics.json` & `outputs/expected_predictions.csv` |
| `src/predict.py` | Loads the serialized bundle and runs validated inference on new data |
| `tests/test_preprocessing.py` | Unit tests for data validation and preprocessing |
| `tests/test_model.py` | Unit and integration tests for training, serialization, and prediction |

## Installation

From the `Linear-Regression/production/` directory:

```bash
pip install -r requirements.txt
```

## Execution Commands

Run all commands from the `Linear-Regression/production/` directory:

1. **Train and save the model**:

   ```bash
   python -m src.train
   ```

2. **Evaluate on the test dataset**:

   ```bash
   python -m src.evaluate
   ```

3. **Run inference on `datasets/sample_input.csv`**:

   ```bash
   python -m src.predict
   ```

4. **Run automated tests**:

   ```bash
   pytest -v
   ```
