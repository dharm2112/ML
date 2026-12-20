# Measured results

These CPU runs used Python 3.12 and LightGBM 4.7.0. The benchmark also used XGBoost 3.4.1 and CatBoost 1.2.10. Scores and timings can vary across environments.

| Result | Rebuild from LightGBM |
|---|---|
| [Housing, fraud, ranking and Iris](projects.json) | `python sklearn/projects.py` |
| [Cross-validation](search.json) | `python sklearn/tune.py` |
| [Churn metrics, history and contributions](churn.json) | `python production/churn.py` |
| [Gradient bins](visualizations/bins.png) and [churn curves](visualizations/churn.png) | `python examples/plots.py` after training |
| [Advanced CPU experiments](advanced.json) | `python examples/advanced.py` |
| [CPU timing and Python allocations](benchmark.json) | `python examples/benchmark.py` |

For the churn report, gain and mean absolute SHAP arrays use tenure, monthly charge, support calls and contract in that order. Confusion matrices use true classes on rows and predictions on columns. See [the evaluation lesson](../theory/25_Evaluation_And_Explainability/README.md).
