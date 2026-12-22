# Scikit-learn experiments

From K-Means run `python sklearn/experiments.py`. The [script](experiments.py) checks agreement with NumPy, performs 24 parameter trials, compares scaling and PCA on Iris and tests several clustering families on two moons.

Read [the saved metrics](../outputs/experiments.json). The synthetic and Iris labels are used only to evaluate partitions. Compare the [estimator notebook](../theory/05_Scikit_Learn/kmeans_sklearn.ipynb) with the [production pipeline](../production/train.py).
