# Production-Oriented Polynomial Regression

This module demonstrates how to structure a Polynomial Regression project with a leak-free Scikit-learn `Pipeline` (`PolynomialFeatures` -> `StandardScaler` -> `Ridge`), cross-validated degree selection, centralized configuration, input validation, model serialization, and automated `pytest` tests.

## Architecture

| File | Responsibility |
| :--- | :--- |
| `src/config.py` | Centralized paths, schema, polynomial/Ridge hyperparameters, and logging setup |
| `src/data_loader.py` | CSV loading and required-column schema validation |
| `src/preprocessing.py` | Feature ordering, numeric casting, and NaN/Inf validation |
| `src/train.py` | Optional CV degree selection, `Pipeline` training, and `joblib` bundle serialization |
| `src/evaluate.py` | Evaluates on `test.csv` and writes `outputs/metrics.json` & `outputs/expected_predictions.csv` |
| `src/predict.py` | Loads the serialized bundle and runs validated inference on new data |
| `tests/test_preprocessing.py` | Unit tests for data loading and preprocessing validation |
| `tests/test_model.py` | Unit and integration tests for from-scratch and production pipelines |

## Installation

From the `Polynomial-Regression/production/` directory:

```bash
pip install -r requirements.txt
```

## Execution Commands

Run all commands from the `Polynomial-Regression/production/` directory:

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
