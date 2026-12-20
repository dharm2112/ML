# Offline datasets

The [Gradient Boosting fixtures](../../Gradient-Boosting/datasets/README.md) retain their original splits. Keep test rows separate from preprocessing, early stopping and threshold selection.

| Task | Training | Test | Target |
|---|---|---|---|
| Housing | [80](housing_train.csv) | [20](housing_test.csv) | price in lakhs |
| Synthetic fraud | [300](fraud_train.csv) | [100](fraud_test.csv) | fraudulent |
| Synthetic churn | [300](churn_train.csv) | [100](churn_test.csv) | churned |

[projects.py](../sklearn/projects.py) creates search queries with six candidates each. The first two features add relevance and the third subtracts it. Noise perturbs each ordering. Relevance grades are 0, 1 or 2. Seeds 42 and 43 create 80 training queries and 20 separate test queries. Iris comes bundled with scikit-learn. The CPU benchmark generates its own numeric data.
