# Experiments

From CatBoost run these commands after [setup](../README.md#quick-start).

| Command | What to compare |
|---|---|
| `python examples/advanced.py` | [NumPy, native Ordered and Plain, one-hot features and custom callbacks](advanced.py) |
| `python production/churn.py` | [Best round, held-out errors and SHAP values](../production/churn.py) |
| `python examples/plots.py` | [Learning curves and partial dependence](plots.py) |
| `python examples/benchmark.py` | [Model size, memory, latency and six estimators](benchmark.py) after installing production/benchmark.txt |

The custom objective runs in Python if optional Numba acceleration is unavailable. On a supported GPU machine use `python examples/benchmark.py --gpu` to add GPU training and save a separate gpu.json report. The prediction timings use CPU inference.
