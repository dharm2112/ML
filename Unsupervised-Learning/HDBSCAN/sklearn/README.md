# Library experiments

Run these scripts from the [module root](../README.md). They use scikit-learn for datasets, transforms and baselines and the standalone hdbscan estimator for clustering.

| Script | Question |
|---|---|
| [library.py](library.py) | How do assigned strength and per-group weights differ? |
| [experiments.py](experiments.py) | How much coverage do we trade for separation across five models and 24 HDBSCAN settings? |
| [preprocessing.py](preprocessing.py) | What changes after scaling, one-hot encoding or PCA? |

The first script uses four default Gaussian centers. The second places two tight clouds close together and two wider clouds farther apart. Keep these samples separate when interpreting [reports](../outputs/README.md).
