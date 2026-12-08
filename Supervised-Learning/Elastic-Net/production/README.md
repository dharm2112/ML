# Production Elastic Net Pipeline

Modular, leak-free `Pipeline` (`StandardScaler` -> `ElasticNet`) with centralized configuration, `GridSearchCV` joint tuning over `(alpha, l1_ratio)`, artifact serialization, and `pytest` verification.

## Commands

Run from `Supervised-Learning/Elastic-Net/production`:

```bash
python -m src.train
python -m src.evaluate
python -m src.predict
pytest -v
```
