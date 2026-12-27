# 5 · Scikit Learn

**Goal** — Inspect fitted arrays and the scikit-learn interface.

Open the notebook [library](library.ipynb).

Install the [requirements](../../README.md#quick-start) and try the seven rows.

```python
import numpy as np
from sklearn.cluster import OPTICS
x = np.array([0,10,1,3,12,15,30])[:, None]
model = OPTICS(min_samples=3, max_eps=5, cluster_method="dbscan", eps=5)
labels = model.fit_predict(x)
print(model.ordering_)
print(model.reachability_[model.ordering_])
print(model.core_distances_, model.predecessor_, labels)
```

fit returns the fitted estimator. fit_predict fits and returns labels_. Both learn from the supplied rows. Neither assigns unseen data to an unchanged tree or model.

| Attribute | Meaning |
|---|---|
| ordering_ | Original row ID at each processing position |
| core_distances_ | Neighborhood scale indexed by original row |
| reachability_ | Best incoming offer indexed by original row |
| predecessor_ | Original row ID that supplied that offer, or −1 for a root |
| labels_ | Extracted flat groups in input order, with −1 for noise |
| cluster_hierarchy_ | Inclusive start and end positions for Xi intervals when Xi is used |

To plot in traversal order, index the reachability array with ordering_. To color the original scatter, use labels_ directly. See the [official estimator reference](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.OPTICS.html).

## Practice

Which expression gives the input row ID of the third point processed?

[Module guide](../../README.md) · [Previous lesson](../04_From_Scratch/README.md) · [Next lesson](../06_Hyperparameter_Tuning/README.md)
