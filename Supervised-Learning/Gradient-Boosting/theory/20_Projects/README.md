# 20 · Three projects on shared repository data

Run `python examples/projects.py` from the Gradient-Boosting directory. [The script](../../examples/projects.py) uses copies of the [Random Forest teaching fixtures](../../../Random-Forest/datasets/README.md) to keep prior train/test splits intact. Housing is educational price data. Fraud and churn are synthetic. These scores describe classroom exercises only. [Full report](../../outputs/projects.json).

## 1. House prices · beginner

[Training](../../datasets/housing_train.csv) has 80 rows and [test](../../datasets/housing_test.csv) has 20. Use area, bedrooms, age, bathrooms, location score and decorative index to predict price in lakhs. Learn medians within each fold. Compare squared, absolute and Huber training losses by three-fold MAE.

The winning model used 80 depth-two trees, rate 0.15 and squared error. Held-out MAE fell from 5.50 to 5.03 lakh. RMSE was 6.92 and R² was 0.943. Inspect zero-based test positions 15, 16 and 7 for the largest absolute errors. The script also fits the 10th and 90th percentiles and reports pinball loss separately.

## 2. Fraud detection · intermediate

[Training](../../datasets/fraud_train.csv) has 11 positives among 300 rows. [Test](../../datasets/fraud_test.csv) has 3 among 100. Impute amount, daily transaction count and distance using medians. Impute the channel with the training mode and one-hot encode it.

Use out-of-fold positive probabilities to choose a threshold maximizing F₂ = 5PR/(4P+R). This favors recall. Fit the final model on all training rows before scoring the untouched test set.

| Threshold | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| 0.5 | 96 | 1 | 3 | 0 |
| About 0.136 | 96 | 1 | 2 | 1 |

Position 33 was a legitimate online transaction with a distance above 400 km. The model missed fraudulent rows 65 and 83 in two different channels. One additional detected case would change recall by 33 percentage points. Obtain more positive observations and validate over time before setting a policy.

## 3. Customer churn · advanced

[Training](../../datasets/churn_train.csv) has 300 rows and [test](../../datasets/churn_test.csv) has 100. Engineer support calls divided by tenure plus one, fit preprocessing and tune log loss. The tuned classifier reduced test log loss from 0.533 to 0.493. At threshold 0.5 it correctly detected 13 of 31 churn cases and produced 9 false positives.

Shuffling support calls increased log loss by about 0.139, the largest increase in this run. The pipeline recomputes the derived feature after permutation. Investigate why the feature is informative before making any causal claims. Continue with [local inference](../../production/README.md).

## Practice

For each project write down one likely source of distribution shift. Design a validation split that represents it. For fraud compare the number of alerts at each threshold with a hypothetical daily review budget.

[Module guide](../../README.md) · [Next lesson](../../production/README.md)
