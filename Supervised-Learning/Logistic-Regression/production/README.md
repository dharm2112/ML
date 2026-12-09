# Production Logistic Regression Pipeline

Modular, leak-free `StandardScaler -> LogisticRegression` classification pipeline with `GridSearchCV` hyperparameter tuning, threshold-aware evaluation, `.joblib` artifact serialization, and `pytest` tests.

## Commands

Run from `Supervised-Learning/Logistic-Regression/production`:

```bash
python -m src.train
python -m src.evaluate
python -m src.predict
pytest -v
```
