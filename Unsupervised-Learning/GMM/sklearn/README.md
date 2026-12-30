# Scikit-learn experiments

Run from the [module root](../README.md).

| Script | Inputs and output |
|---|---|
| [library.py](library.py) | Fit 500 blobs, export parameters, probabilities and generated samples, then compare a Bayesian fit with eight available components. |
| [selection.py](selection.py) | Split 600 observations into 480 training and 120 validation rows. Compare four covariance types across K = 1 through 7 and rerun initialization under three seeds. |

Sort the [candidate table](../outputs/selection.csv) by increasing BIC and compare validation scores. The synthetic labels enter only the external metrics.
