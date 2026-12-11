"""Worked impurity, gain and regression examples from the learning guide."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "from-scratch"))
from decision_tree import impurity, information_gain


if __name__ == "__main__":
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    mask = np.arange(8) < 4
    for criterion in ["entropy", "gini", "classification_error"]:
        print(criterion, "parent:", impurity(y, criterion), "left:", impurity(y[mask], criterion),
              "right:", impurity(y[~mask], criterion), "reduction:", information_gain(y, mask, criterion))
    target = np.array([1., 2., 3., 8., 9., 10.])
    left = np.arange(6) < 3
    for criterion in ["squared_error", "absolute_error"]:
        print(criterion, "parent:", impurity(target, criterion), "reduction:", information_gain(target, left, criterion))
    print("Leaf predictions (squared error):", target[left].mean(), target[~left].mean())
    print("Outlier targets [1,2,100]: mean vs median =", np.mean([1, 2, 100]), np.median([1, 2, 100]))
