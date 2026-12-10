# NumPy KNN

Run from the KNN directory: `python from-scratch/knn.py`.

`distances(X, query, metric, p)` calculates Euclidean, Manhattan, Minkowski, Chebyshev, Hamming or cosine distance. `KNNClassifier` provides `fit`, `predict`, `predict_proba`, and `kneighbors`; `KNNRegressor` provides `fit`, `predict`, and `kneighbors`. Both accept `n_neighbors`, `weights`, `metric`, and `p`.

The demo uses three 2D points and query (1,0). Expect distances [1,1,√10], class A, and a uniform regression prediction of 23.3333. Change weights to `distance` to get approximately 18.413 for regression.

Read the code from top to bottom. It intentionally uses a full stable sort for clarity. Equal-distance cutoff ties use training order; equal class votes choose the smallest sorted class. Exact matches suppress nonzero-distance weights. Numeric features must be a finite, nonempty 2D matrix; scale them using training statistics before fitting. Cosine rejects zero vectors.

The implementation is educational: single-target outputs, dense numeric features, no tree acceleration and no sklearn estimator/clone protocol. Comparison and edge-case tests live in [production/tests/test_knn.py](../production/tests/test_knn.py).
