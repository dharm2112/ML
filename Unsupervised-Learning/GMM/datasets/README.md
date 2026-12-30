# Offline inputs

| Source | Contents |
|---|---|
| [Orders](transactions.csv) | 2,178 simulated purchases from [K-Means](../../K-Means/datasets/README.md), reused via HDBSCAN. As of 1 January 2025 compute days since last order, order count and total amount in arbitrary units. |
| [Events](fraud_train.csv) | 300 simulated rows from [HDBSCAN](../../HDBSCAN/datasets/README.md). Use amount, daily count and distance in kilometers. The fraudulent flag is for evaluation only. |
| [Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) | 1,797 built-in handwritten images. Flatten the 64 pixels and keep digit labels separate. |
| [NumPy examples](../from-scratch/em.py) | Four positions on a line and 600 correlated points generated with seed 42. |

The [library demo](../sklearn/library.py) uses a separate three-center make_blobs example. No remote data download is required.
