# Scikit-learn KNN

Run `python sklearn/knn.py` from the KNN directory. This fits a StandardScaler + KNeighborsClassifier pipeline on Iris, prints predictions and probabilities, reports held-out accuracy and retrieves neighbors in scaled feature space.

| API | Meaning |
| :--- | :--- |
| `fit(X, y)` | Store training data, labels and optional search structure |
| `predict(X)` | Predicted classes or regression values |
| `predict_proba(X)` | Classification vote fractions, columns in `classes_` order |
| `kneighbors(X)` | Distances and integer positions in the fitted training data |
| `score(X, y)` | Accuracy for classifier, R² for regressor |

| Parameter | Meaning |
| :--- | :--- |
| `n_neighbors` | K; must fit within every training fold |
| `weights` | `uniform` or `distance` (library also accepts callable weights) |
| `metric` | Distance name/callable; backend support varies |
| `p` | Minkowski exponent; 1=Manhattan, 2=Euclidean; relevant to Minkowski |
| `algorithm` | `auto`, `brute`, `kd_tree`, `ball_tree` |
| `leaf_size` | Tree leaf size; affects speed/memory, not vote smoothing |

Use `KNeighborsRegressor` for numeric targets; a runnable housing regression is in [practical_projects.py](../examples/practical_projects.py). Both grid and randomized searches, metric comparison and Logistic Regression baselines are demonstrated there. `model[-1].kneighbors(model[:-1].transform(query))` correctly applies preprocessing before searching; raw features passed directly to the inner estimator would use incompatible units.
