# XGBoost datasets

The projects use the original educational splits from [Gradient Boosting](../../Gradient-Boosting/theory/20_Projects/README.md). Use the training files for fitting and validation. Reserve the test files for final evaluation.

| Project | Training rows | Test rows | Target |
|---|---|---|---|
| Housing | [80](housing_train.csv) | [20](housing_test.csv) | `price` in lakhs |
| Fraud | [300](fraud_train.csv) | [100](fraud_test.csv) | `fraudulent`, 1 for fraud |
| Churn | [300](churn_train.csv) | [100](churn_test.csv) | `churned`, 1 for churn |

Fraud and churn observations are synthetic. The fraud test split contains only three positive cases. The [ranking project](../examples/projects.py) generates 70 synthetic queries with eight products each and keeps whole queries together.

The [data loader](../production/src/data_loader.py) separates targets from inputs. For churn inference, supply only the four customer fields in the [service schema](../production/api/schemas.py).
