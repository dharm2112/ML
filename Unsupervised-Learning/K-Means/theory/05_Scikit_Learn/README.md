# 5 · Scikit Learn

**Goal** — Inspect the scikit-learn estimator.

Open [kmeans sklearn](kmeans_sklearn.ipynb) in JupyterLab.

After [setup](../../README.md#quick-start), inspect the same four addresses.

```python
import numpy as np
from sklearn.cluster import KMeans
x = np.array([[1.], [3.], [9.], [11.]])
km = KMeans(n_clusters=2, n_init=10, random_state=42)
labels = km.fit_predict(x)
print(km.cluster_centers_, km.inertia_, km.n_iter_)
print(km.predict([[8.]]), km.transform([[8.]]))
```

fit learns centers and returns the estimator. labels_ holds assignments. fit_predict returns those assignments. predict assigns new rows without moving centers. transform returns Euclidean distances to all centers. fit_transform fits first and then returns that distance matrix. Both fitting shortcuts retrain, so use predict or transform at inference.

At x=8 the two distances are 6 and 2 in center order [2,10]. Squaring the smallest distance gives 4. A transform column is neither a membership probability nor a standardized confidence score.

The [trainer](../../production/train.py) serializes preprocessing and centers together with joblib. [Inference](../../production/predict.py) restores the artifact and validates its version. Only load files from a trusted source.

## Practice

Reconstruct inertia from transform(X) without reading labels_.

[Module guide](../../README.md) · [Previous lesson](../04_From_Scratch/README.md) · [Next lesson](../06_Hyperparameter_Tuning/README.md)
