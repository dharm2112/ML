# 5 · Scikit Learn

**Goal** — Use the scikit-learn interface.

Open the notebook [sklearn dbscan](sklearn_dbscan.ipynb).

After [installation](../../README.md#quick-start), run this example in the notebook.

```python
import numpy as np
from sklearn.cluster import DBSCAN
x = np.array([0,1,2,3,7,8,9,13])[:,None]
model = DBSCAN(eps=1, min_samples=3, metric="euclidean")
labels = model.fit_predict(x)
print(labels, model.core_sample_indices_, model.components_.ravel())
```

fit returns the estimator. fit_predict returns the training labels. labels_ contains the assignments including −1. core_sample_indices_ indexes the original rows. components_ contains copies of the core samples, [1,2,8] here. Count clusters with len(set(labels) - {-1}).

| Parameter | Meaning |
|---|---|
| eps | Maximum distance for a direct neighborhood step |
| min_samples | Required count including self. With sample weights the condition uses neighborhood weight |
| metric | Distance function, such as euclidean, manhattan, haversine or precomputed |
| p | Minkowski exponent when metric is minkowski |
| algorithm | auto, brute, kd_tree or ball_tree for neighbor search |
| leaf_size | Tree leaf size affecting construction, memory and query cost |
| n_jobs | Parallel workers for neighbor search where supported |

There is no conventional predict method. Calling fit_predict again creates a new partition. See [the official API](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html) and [our serving rule](../12_Production/README.md).

## Practice

Construct a Boolean mask for border rows from labels_ and core_sample_indices_.

[Module guide](../../README.md) · [Previous lesson](../04_From_Scratch/README.md) · [Next lesson](../06_Hyperparameter_Tuning/README.md)
