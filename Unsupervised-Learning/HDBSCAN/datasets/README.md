# Offline inputs

| Input | Origin and use |
|---|---|
| [Orders](transactions.csv) | [K-Means simulation](../../K-Means/datasets/README.md), 2,178 orders in arbitrary currency units. Aggregate by customer before clustering. |
| [Transactions](fraud_train.csv) | [OPTICS sample](../../OPTICS/datasets/README.md), 300 simulated events. Keep fraudulent out of the fit. |
| [Coordinates](locations.csv) | [OPTICS generator](../../OPTICS/examples/projects.py), 180 simulated latitude and longitude pairs in degrees. Add one isolated point in memory. |
| [Mall Customers](../../K-Means/datasets/Mall_Customers.csv) | Shared 200-row [public sample and source](../../K-Means/datasets/README.md). Use income and spending score only. |

The [experiments](../sklearn/README.md) also generate blobs with seed 42 and load the built-in scikit-learn digits dataset. No external data download is needed after installation.
