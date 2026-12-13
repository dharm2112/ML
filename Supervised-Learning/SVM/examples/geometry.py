"""Manual geometry, a Gram matrix and held-out NumPy predictions."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "from-scratch"))
from linear_svm import LinearSVMScratch, hinge_loss


if __name__ == "__main__":
    w, b = np.array([3., 4.]), -5.
    points = np.array([[1., 1.], [0., 0.]])
    scores = points @ w + b
    print("Scores, signed distances, hinge", scores, scores / np.linalg.norm(w), hinge_loss([1, -1], scores))
    gram = (1 + points @ points.T) ** 2
    print("Polynomial Gram matrix and eigenvalues", gram, np.linalg.eigvalsh(gram))
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 2))
    y = np.where(X[:, 0] + X[:, 1] + rng.normal(0, 0.3, len(X)) > 0, 1, -1)
    mean, std = X[:150].mean(axis=0), X[:150].std(axis=0)
    X = (X - mean) / std
    model = LinearSVMScratch().fit(X[:150], y[:150])
    print("Held-out accuracy", np.mean(model.predict(X[150:]) == y[150:]))
