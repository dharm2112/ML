"""Iris API tour: prediction, probabilities, score and transformed neighbors."""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights="distance", metric="minkowski", p=2, algorithm="auto", leaf_size=30))
    model.fit(X_train, y_train)
    print("Predictions:", model.predict(X_test[:3]))
    print("Probabilities (class order):", model[-1].classes_, model.predict_proba(X_test[:3]))
    print("Accuracy:", model.score(X_test, y_test))
    print("Distances and training indices:", model[-1].kneighbors(model[:-1].transform(X_test[:1])))


if __name__ == "__main__":
    main()
