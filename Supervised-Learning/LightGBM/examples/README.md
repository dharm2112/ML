# Experiments

Run from the [module root](../README.md#quick-start).

| Script | Experiment |
|---|---|
| [internals.py](internals.py) | Recover a sibling histogram, compensate sampled rows and bundle indicators |
| [advanced.py](advanced.py) | Compare custom derivatives, GOSS, DART, quantization and constrained continuation on CPU |
| [plots.py](plots.py) | Rebuild the gradient diagram and churn curves after training |
| [benchmark.py](benchmark.py) | Compare LightGBM, XGBoost and CatBoost after installing production/benchmark.txt |

Run `python examples/internals.py` first. The two sampled small-gradient rows each receive weight four. Check the [derivation](../theory/09_GOSS/README.md).
