"""Manual distance calculations and why scale changes nearest neighbors."""
from pathlib import Path
import sys
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "from-scratch"))
from knn import distances


if __name__ == "__main__":
    X, query = np.array([[1, 2], [4, 6], [2, 8]]), np.array([1, 1])
    for metric in ["euclidean", "manhattan", "minkowski", "chebyshev", "hamming", "cosine"]:
        print(metric, distances(X, query, metric, p=3))
    houses = np.array([[1000, 1], [2000, 3], [1500, 5]])
    query = np.array([[1400, 1]])
    print("Raw distances:", distances(houses, query[0]))
    for scaler in [StandardScaler(), MinMaxScaler()]:
        transformed = scaler.fit_transform(houses)
        print(type(scaler).__name__, distances(transformed, scaler.transform(query)[0]))
