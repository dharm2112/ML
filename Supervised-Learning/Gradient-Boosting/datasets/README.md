# Gradient Boosting datasets

These [Random Forest teaching datasets](../../Random-Forest/datasets/README.md) retain their original splits. Fit preprocessing and select parameters within the training folds. Use the test split for final evaluation.

| Project | Target | Training rows | Test rows |
|---|---|---:|---:|
| Housing | `price` in lakhs | [80](housing_train.csv) | [20](housing_test.csv) |
| Fraud | `fraudulent` | [300](fraud_train.csv) | [100](fraud_test.csv) |
| Customer churn | `churned` | [300](churn_train.csv) | [100](churn_test.csv) |

Housing is educational data. Fraud and churn are synthetic. See [lesson 20](../theory/20_Projects/README.md) for feature definitions, preprocessing and evaluation.
