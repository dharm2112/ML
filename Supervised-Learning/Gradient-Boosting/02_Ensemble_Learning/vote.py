"""Compare hard votes, averaged probabilities and out-of-fold stacking."""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

if __name__ == "__main__":
    X, y = load_iris(return_X_y=True)
    train, test, labels, truth = train_test_split(X, y, stratify=y, random_state=42)
    learners = [("tree", DecisionTreeClassifier(max_depth=2, random_state=42)),
                ("knn", KNeighborsClassifier()), ("logistic", LogisticRegression(max_iter=500))]
    probabilities = np.array([model.fit(train, labels).predict_proba(test) for _, model in learners])
    hard = [np.bincount(row).argmax() for row in probabilities.argmax(axis=2).T]
    soft = probabilities.mean(axis=0).argmax(axis=1)
    stack = StackingClassifier(learners, cv=3).fit(train, labels)
    print("Hard", np.mean(hard == truth), "soft", np.mean(soft == truth),
          "stack", stack.score(test, truth))
