# CatBoost results

| Saved result | Reproduce from CatBoost |
|---|---|
| [Churn metrics, history and feature importance](churn.json) | `python production/churn.py` |
| [Housing, fraud, Iris and ranking](projects.json) | `python sklearn/projects.py` |
| [Cross-validation](search.json) | `python sklearn/tune.py` |
| [Native and educational comparisons](advanced.json) | `python examples/advanced.py` |
| [Learning curves](visualizations/learning.png) and [partial dependence](visualizations/dependence.png) | `python examples/plots.py` after training |
| [CPU profile](benchmark.json) | `python examples/benchmark.py` after training and installing benchmark dependencies |

Churn importance arrays follow tenure, monthly charge, support calls and contract. Confusion matrices put actual classes on rows. All classification reports use label 1 as positive.

## CPU benchmark

The saved run used Python 3.12, CatBoost 1.2.10, scikit-learn 1.4.2, XGBoost 3.4.1 and LightGBM 4.7.0. Each model uses 60 estimators, 4,500 fit rows and 1,500 test rows. Other defaults vary. The table reports one fit and the median of 20 warm batch predictions.

| Model | ROC-AUC | Fit seconds | Batch ms |
|---|---:|---:|---:|
| CatBoost | 0.9757 | 0.61 | 0.86 |
| LightGBM | 0.9739 | 0.09 | 4.94 |
| XGBoost | 0.9769 | 2.13 | 1.93 |
| Gradient Boosting | 0.9519 | 2.94 | 1.70 |
| Random Forest | 0.9766 | 0.92 | 10.01 |
| AdaBoost | 0.8983 | 1.06 | 10.64 |

Numeric synthetic features isolate this comparison from categorical preprocessing. Rankings can change with tuning, hardware and library versions. The separate churn profile includes validation and preprocessing but excludes HTTP transport.
