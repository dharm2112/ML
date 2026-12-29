# 05 Library Implementation

**Goal** — Read model attributes and export membership vectors.

## Fit and inspect

```python
import hdbscan
from sklearn.datasets import make_blobs

X, y = make_blobs(n_samples=500, centers=4, random_state=42)
model = hdbscan.HDBSCAN(min_cluster_size=10, min_samples=5,
                        prediction_data=True, gen_min_span_tree=True)
labels = model.fit_predict(X)
print(labels[:10], model.probabilities_[:10])
```

The generated y stays outside the fit. This repository uses the standalone package. Here k counts other neighbors. When matching the scikit-learn estimator, account for its inclusion of the point itself.

| Attribute | Unit | Interpretation |
|---|---|---|
| labels_ | row | Branch ID or −1 |
| probabilities_ | row | Strength in assigned cluster, zero for noise |
| outlier_scores_ | row | GLOSH local outlier ranking, higher is more unusual |
| cluster_persistence_ | selected group | Normalized persistence |
| minimum_spanning_tree_ | edge | Graph retained with gen_min_span_tree |
| single_linkage_tree_ | merge | Children, merge distance and size |
| condensed_tree_ | split or exit | Parent, child, lambda and child size |

[Library script](../../sklearn/library.py) writes [membership vectors](../../outputs/memberships.csv). Reload with `pandas.read_csv("outputs/memberships.csv")`. Filter label −1 before indexing persistence because Python interprets −1 as the last element.

**Try it.** Compare the weakest assigned observation with the largest outlier score. Inspect both rows before assuming they coincide.

[Open the notebook](soft.ipynb)

[Previous lesson](../04_From_Scratch/README.md) · [Module guide](../../README.md) · [Next lesson](../06_Hyperparameter_Tuning/README.md)
