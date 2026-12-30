# 08 Model Selection

**Goal** — Count free parameters and select a model.

## Select on the same rows and feature scale

For K components and d dimensions count K−1 independent weights, Kd mean entries and the covariance parameters from lesson 6. With p free values and n training rows,

$$\mathrm{AIC}=2p-2\ell,\qquad \mathrm{BIC}=p\log n-2\ell.$$

Smaller values are preferred. Both penalize extra terms that may improve training likelihood. These criteria are guides for mixture models, where coincident components and vanishing weights can violate standard regularity assumptions.

[The selection script](../../sklearn/selection.py) reserves 120 of 600 observations for validation. It fits seven counts under four covariance rules on the other 480. The full model with K = 3 has 2 + 6 + 9 = 17 free values. Its training mean log density is −3.293680. Thus $\ell\approx480(-3.293680)=-1580.9664$, AIC ≈ 3195.93 and BIC ≈ 3266.89. Both minima favor this model in the [saved grid](../../outputs/selection.csv).

![AIC and BIC](../../outputs/visualizations/criteria.png)

| Metric | What it answers |
|---|---|
| Validation mean log density | How well does the fitted distribution explain unseen rows? Higher is better. |
| Silhouette | Are hard assignments close internally and far apart? Undefined for one group. |
| Adjusted Rand Index | How often do predicted and reference pairs agree after chance correction? |
| Normalized Mutual Information | How much information do predicted groups share with reference classes? |

ARI and NMI use synthetic truth only for evaluation. Density components need not coincide with real classes. A flexible fit can use two components to approximate one skewed group.

**Exercise.** Raise K by one at d = 2 under full covariance. Six parameters are added. At n = 480, total log-likelihood must improve by more than $3\log(480)\approx18.52$ to lower BIC.

[Open the notebook](criteria.ipynb)

[Previous lesson](../07_Hyperparameter_Tuning/README.md) · [Module guide](../../README.md) · [Next lesson](../09_Advanced_Concepts/README.md)
