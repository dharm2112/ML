# 6 · Scikit Learn

**Goal** — Use SciPy and scikit-learn correctly.

Open the notebook [library check](library_check.ipynb).

After [setup](../../README.md#quick-start), try both libraries on the same data.

```python
import numpy as np
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.cluster import AgglomerativeClustering
from matplotlib import pyplot as plt

x = np.array([[0.], [2.], [7.], [10.]])
z = linkage(x, method="average")
print(fcluster(z, 4, criterion="distance"))
dendrogram(z, labels=list("ABCD"))
plt.axhline(4, linestyle="--")
plt.show()

model = AgglomerativeClustering(n_clusters=2, metric="euclidean",
                                linkage="average", compute_distances=True)
print(model.fit_predict(x))
print(model.children_, model.distances_)
```

fit returns the fitted estimator. labels_ describes the training rows. fit_predict fits and returns labels. children_ holds the merged IDs. distances_ holds their heights when requested or when a distance threshold is used. For a height cut set n_clusters=None, distance_threshold=4 and compute_full_tree=True.

SciPy accepts observations or a one-dimensional condensed distance vector. Passing a square distance matrix directly makes its rows look like features. Use scipy.spatial.distance.squareform to condense it. Scikit-learn accepts a square distance matrix with metric="precomputed" for supported linkages. Use SciPy for centroid linkage.

The [training script](../../production/train.py) saves the fitted tree, preprocessing and a separate assignment rule. Loading the tree restores historical labels. It does not add a native predict method.

## Practice

Why can SciPy labels [1,1,2,2] represent the same result as [0,0,1,1]?

[Module guide](../../README.md) · [Previous lesson](../05_From_Scratch/README.md) · [Next lesson](../07_Hyperparameter_Tuning/README.md)
