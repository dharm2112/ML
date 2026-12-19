# 23 · Projects

**Goal** — Compare four end-to-end experiments.

Run from AdaBoost after installing the [benchmark dependencies](../../production/benchmark.txt).

| Project | Command | Result to reproduce |
|---|---|---|
| Simulated loan approval | `python production/train.py` | [ROC-AUC 0.857](../../outputs/loans.json) with tuned trees and debt share |
| Handwritten digits | `python sklearn/projects.py` | [428/450 correct](../../outputs/projects.json) with a 10×10 confusion matrix and 8×8 importance map |
| Housing prices | Same script | MAE of 7.56 lakhs for R2 and 5.45 for Random Forest |
| Ensemble comparison | `python examples/benchmark.py` | [Six classifiers](../../outputs/benchmark.json) on identical raw features and splits |

The benchmark uses 50 estimators per model. CatBoost reached AUC 0.858, Gradient Boosting 0.847, Random Forest 0.846, LightGBM 0.845, AdaBoost 0.835 and XGBoost 0.830. Equal tree counts give different compute budgets. These single-split results describe this dataset only. The tuned loan pipeline uses an extra feature and a search, so compare the six raw-feature runs separately.

## Practice

Find the largest off-diagonal digit count. Design a repeated-fold comparison with equal tuning budgets.

[Module guide](../../README.md) · [Previous lesson](../22_Advanced_Theory/README.md) · [Next lesson](../24_Production_And_Interviews/README.md)
