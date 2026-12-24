# NumPy DBSCAN

From DBSCAN run `python from-scratch/density.py`. In [density.py](density.py), follow fit → visit → neighbors → expand. Inspect the trace to see tentative noise become border. Try changing the radius and minimum support independently.

The implementation takes a finite numeric matrix and computes Minkowski distances on demand. It supports fit and fit_predict. [The reference check](../sklearn/experiments.py) verifies the two-moons core indices and assignments against scikit-learn.
