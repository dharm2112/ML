# Offline teaching datasets

The [LightGBM fixtures](../../LightGBM/datasets/README.md) retain their original partitions. Use the training files for fitting, early stopping and threshold selection. Reserve the test files for final evaluation.

| Dataset | Training rows | Test rows | Label |
|---|---:|---:|---|
| Synthetic churn | [300](churn_train.csv) | [100](churn_test.csv) | churned |
| Educational housing | [80](housing_train.csv) | [20](housing_test.csv) | price in lakhs |
| Synthetic fraud | [300](fraud_train.csv) | [100](fraud_test.csv) | fraudulent |

The [project script](../sklearn/projects.py) also loads Iris from scikit-learn and generates grouped search examples. [Advanced training](../examples/advanced.py) generates a separate synthetic student table. The [CPU benchmark](../examples/benchmark.py) uses 6,000 synthetic numeric records. These experiments use fixed seeds and require no dataset downloads.
