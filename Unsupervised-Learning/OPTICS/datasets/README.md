# Offline datasets

| Dataset | Origin and use |
|---|---|
| [Mall Customers](Mall_Customers.csv) | Same 200 customers as [DBSCAN](../../DBSCAN/datasets/README.md). Only income and spending score enter the model. |
| [Simulated transactions](fraud_train.csv) | Same 300 synthetic rows as [DBSCAN](../../DBSCAN/datasets/README.md). The experiment uses amount, daily count and distance. Fraud labels are reserved for retrospective evaluation. |
| [GPS coordinates](locations.csv) | [Generator](../examples/projects.py) creates 180 simulated observations in three groups of 60. Coordinates represent no actual individuals. |

The [comparison](../sklearn/experiments.py) generates three Gaussian groups of 80 observations each with seed 42. The seven-point hand example is in [ordering.py](../from-scratch/ordering.py).
