# 05 Library Implementation

**Goal** — Inspect the fitted object and generate new rows.

## Fit a first mixture

```python
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

X, y = make_blobs(n_samples=500, centers=3, random_state=42)
model = GaussianMixture(n_components=3, random_state=42).fit(X)
print(model.predict(X[:3]))
print(model.predict_proba(X[:3]))
print(model.score(X), model.score_samples(X).mean())
generated, component_ids = model.sample(10)
```

The [library example](../../sklearn/library.py) saves [per-row probabilities](../../outputs/memberships.csv) and [new samples](../../outputs/samples.csv). The source component returned by sample is drawn before generating a row. In an overlap, predict may choose another component for that same row.

| Inspect | Meaning |
|---|---|
| weights_, means_ | Prior fractions and component centers |
| covariances_, precisions_ | Spread matrices and their inverse representation |
| converged_, n_iter_ | Whether the stopping test passed and how many iterations the retained run used |
| lower_bound_ | Training objective estimate at the retained fit |

score averages log density. score_samples returns one value per row. To recover total log-likelihood multiply score by the number of rows. Use predict_proba for the full posterior vector and predict for its winning index.

**Exercise.** Open [the model summary](../../outputs/library.json) and find the largest weight. Predict whether it must win at every observation. Test a point near another center.

[Open the notebook](posterior.ipynb)

[Previous lesson](../04_From_Scratch/README.md) · [Module guide](../../README.md) · [Next lesson](../06_Covariance_Types/README.md)
