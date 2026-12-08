# Production Lasso Regression Pipeline

Modular, leak-free `Pipeline` (`StandardScaler` -> `Lasso`) with centralized configuration, `GridSearchCV` alpha tuning, feature-selection reporting, artifact serialization, and `pytest` verification.

## Commands

Run from `Supervised-Learning/Lasso-Regression/production`:

```bash
python -m src.train
python -m src.evaluate
python -m src.predict
pytest -v
```
