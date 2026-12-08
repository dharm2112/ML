# Production Ridge Regression Pipeline

Modular, leak-free `Pipeline` (`StandardScaler` -> `Ridge`) with centralized configuration, `GridSearchCV` alpha tuning, artifact serialization, and `pytest` verification.

## Commands

Run from `Supervised-Learning/Ridge-Regression/production`:

```bash
python -m src.train
python -m src.evaluate
python -m src.predict
pytest -v
```
